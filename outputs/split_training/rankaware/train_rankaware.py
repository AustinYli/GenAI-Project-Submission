"""Train and select rank-aware splitter adapters within the frozen outer folds."""

import argparse
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys
from tempfile import mkdtemp
from time import perf_counter


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CV = OUT.parent / 'cv'
STAGED = ROOT / 'outputs' / 'reranker' / 'staged'
RANKER = STAGED.parent / 'rankaware'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STAGED))
sys.path.insert(0, str(RANKER))

from common.data import load_queries
from hybrid_claims.llm_generate import DESIGN, write_json
from hybrid_claims.split_training_dpo import (
    CV_PRECISIONS, LEARNING_RATES, LORA_SETTINGS, MODELS, build_lora_config,
    dpo_training_args, load_base_model, verified_cv_fold,
)
from hybrid_claims.split_training_generation import demo_messages, read_json, run_generation, user_turn
from stage1_select import bundle_pairs, fingerprint, score_heldout


FOLDS = ('fold_1', 'fold_2')
EPOCHS = 3
MODEL = '3b'
SAMPLE_COUNT = 8
CRITERION = 'Held-out complete@10 with the selected fold DPO reranker, selection C and top-up'
TIE_BREAK = 'Earlier epoch, then smaller learning rate'
RESUME_FILES = ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def save_result(path, result):
    if path.exists():
        if read_json(path) != result:
            raise ValueError(f'Existing artifact differs from the fixed result at {path}')
    else:
        write_json(path, result)


def preference_rows(bundle, fold, prompt, queries):
    expected = {'model': MODEL, 'prompt': prompt, 'base_precision': CV_PRECISIONS[prompt],
                'samples_per_train_question': SAMPLE_COUNT, 'train_questions': len(fold['train'])}
    if any(type(bundle.get(key)) is not type(value) or bundle[key] != value for key, value in expected.items()):
        raise ValueError('Preference file metadata differs from the fixed training fold or prompt')
    train = set(fold['train'])
    history = demo_messages() if prompt == 'few' else []
    seen, rows = set(), []
    for pair in bundle['pairs']:
        qid = pair['qid']
        if type(qid) is not int or qid not in train or qid in seen:
            raise ValueError(f'Unexpected or repeated training ID {qid}')
        seen.add(qid)
        messages = [*history, user_turn(queries[qid]['query'])]
        chosen, rejected = pair['chosen'], pair['rejected']
        rewards = pair['chosen_reward'], pair['rejected_reward']
        if (pair['prompt'] != messages or not isinstance(chosen, str) or not isinstance(rejected, str)
                or chosen == rejected or not all(type(reward) in (float, int) and isfinite(reward)
                                                  and 0 <= reward <= 1 for reward in rewards)
                or rewards[0] - rewards[1] + 1e-12 < 0.10):
            raise ValueError(f'Invalid prompt or reward ordering for training question {qid}')
        rows.append({'prompt': messages, 'chosen': [{'role': 'assistant', 'content': chosen}],
                     'rejected': [{'role': 'assistant', 'content': rejected}]})
    if not rows:
        raise ValueError('No train-only rank-aware preference pairs are available')
    return rows, sorted(seen)


def training_design(fold_name, prompt, pairs_sha256, folds_sha256, qids):
    return {'fold': fold_name, 'prompt': prompt, 'pair_qids': qids, 'pairs_sha256': pairs_sha256,
            'folds_sha256': folds_sha256, 'model': list(MODELS[MODEL]), 'precision': CV_PRECISIONS[prompt],
            'lora': LORA_SETTINGS, 'seed': DESIGN['seed'], 'batch_size': 1, 'gradient_accumulation': 8,
            'epochs': EPOCHS, 'gradient_checkpointing': True, 'beta': 0.1,
            'precompute_disabled_adapter_reference': True, 'resume': 'Full Trainer state at each epoch'}


def checkpoint_records(trial):
    records = []
    for marker in sorted(trial.glob('attempt_*/checkpoint-*/epoch_complete.json')):
        point = read_json(marker)
        checkpoint = marker.parent
        state = read_json(checkpoint / 'trainer_state.json')
        if (point['relative_path'] != checkpoint.relative_to(trial).as_posix()
                or point['step'] != state['global_step'] or checkpoint.name != f"checkpoint-{point['step']}"
                or abs(state['epoch'] - point['epoch']) > 1e-6
                or not all((checkpoint / name).is_file() for name in RESUME_FILES)
                or point['adapter_sha256'] != fingerprint(checkpoint)):
            raise ValueError(f'Invalid durable epoch checkpoint at {checkpoint}')
        records.append(point)
    records.sort(key=lambda point: point['epoch'])
    if [point['epoch'] for point in records] != list(range(1, len(records) + 1)) or len(records) > EPOCHS:
        raise ValueError(f'Expected each completed epoch in sequence at {trial}')
    return records


def new_attempt(trial):
    attempts = [int(match[1]) for path in trial.iterdir()
                if (match := re.fullmatch(r'attempt_([0-9]+)', path.name))]
    attempt = trial / f'attempt_{max(attempts, default=0) + 1}'
    attempt.mkdir()
    return attempt


def preference_dataset(arm, pairs_sha256, rows):
    from datasets import Dataset, load_from_disk

    output = arm / 'trainer_data' / pairs_sha256
    if not output.exists():
        output.parent.mkdir(exist_ok=True)
        pending = Path(mkdtemp(prefix='pending_', dir=output.parent))
        Dataset.from_list(rows).save_to_disk(str(pending))
        pending.rename(output)
    dataset = load_from_disk(str(output))
    if dataset.to_list() != rows:
        raise ValueError(f'Cached DPO dataset differs from validated preferences at {output}')
    return dataset


def fit_trial(arm, design, rows, lr):
    trial = arm / f'lr_{lr:g}'
    trial.mkdir(parents=True, exist_ok=True)
    trial_design = {**design, 'lr': lr}
    save_result(trial / 'design.json', trial_design)
    completed = checkpoint_records(trial)
    if len(completed) < EPOCHS:
        run_trial(trial, trial_design, rows, completed)
        completed = checkpoint_records(trial)
    if len(completed) != EPOCHS:
        raise RuntimeError(f'Training finished without all saved epoch checkpoints at {trial}')
    status = {'status': 'complete', 'design_sha256': digest(trial / 'design.json'), 'checkpoints': completed,
              'precision': design['precision'], 'lr': lr, 'pairs': len(rows),
              'gpu_job_wall_seconds': sum(row['gpu_job_wall_seconds'] for row in completed),
              'peak_vram_gib': max(row['peak_vram_gib'] for row in completed)}
    save_result(trial / 'training.json', status)
    return status


def run_trial(trial, design, rows, completed):
    from importlib.metadata import version

    import torch
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer

    resume = (trial / completed[-1]['relative_path']).resolve() if completed else None
    versions = {name: version(name) for name in ('torch', 'transformers', 'trl', 'peft', 'accelerate', 'datasets',
                                                  'bitsandbytes')}
    if completed and completed[-1]['versions'] != versions:
        raise ValueError('Cannot resume a training checkpoint with different package versions')
    dataset = preference_dataset(trial.parent, design['pairs_sha256'], rows)
    attempt = new_attempt(trial)
    empty_cache_steps = 1 if design['precision'] == 'nf4' else None
    save_result(attempt / 'attempt.json', {'initial_epoch': len(completed), 'resume_from': str(resume) if resume else None,
                                           'versions': versions, 'design_sha256': digest(trial / 'design.json'),
                                           'torch_empty_cache_steps': empty_cache_steps})

    class RecordEpoch(TrainerCallback):
        def __init__(self):
            self.started = perf_counter()

        def on_save(self, args, state, control, **kwargs):
            epoch = round(state.epoch)
            if abs(epoch - state.epoch) > 1e-6 or not 1 <= epoch <= EPOCHS:
                raise ValueError(f'Expected a complete saved training epoch, got {state.epoch}')
            checkpoint = attempt / f'checkpoint-{state.global_step}'
            if not all((checkpoint / name).is_file() for name in RESUME_FILES):
                raise RuntimeError(f'Missing resumable Trainer files at {checkpoint}')
            marker = {'epoch': epoch, 'step': state.global_step,
                      'relative_path': checkpoint.relative_to(trial).as_posix(),
                      'adapter_sha256': fingerprint(checkpoint),
                      'gpu_job_wall_seconds': perf_counter() - self.started,
                      'peak_vram_gib': torch.cuda.max_memory_reserved() / (1024 ** 3), 'versions': versions}
            save_result(checkpoint / 'epoch_complete.json', marker)
            print(f'{trial.parent.parent.name} {design["prompt"]} LR {design["lr"]:g}: saved epoch {epoch}',
                  flush=True)
            self.started = perf_counter()
            torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(DESIGN['seed'])
    torch.cuda.reset_peak_memory_stats()
    callback = RecordEpoch()
    base, tokenizer = load_base_model(MODEL, design['precision'])
    config = dpo_training_args(DPOConfig, attempt, design['lr'], EPOCHS)
    config.save_only_model = False
    config.torch_empty_cache_steps = empty_cache_steps
    trainer = DPOTrainer(model=base, ref_model=None, args=config, train_dataset=dataset,
                         processing_class=tokenizer, peft_config=build_lora_config(), callbacks=[callback])
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)


def selected_reranker(fold_name, heldout):
    path = STAGED / fold_name / 'selection.json'
    original = read_json(path)
    selected = original['selected_dpo']
    adapter = (STAGED / selected['adapter']).resolve()
    if (original['fold'] != fold_name or original['question_ids'] != heldout or selected['fold'] != fold_name
            or selected['question_ids'] != heldout or selected['beta'] not in (0.1, 1.0)
            or not adapter.is_relative_to((STAGED / fold_name).resolve())
            or selected['adapter_sha256'] != fingerprint(adapter)):
        raise ValueError(f'Invalid fold-specific Stage 1 DPO reranker selection at {path}')
    return adapter, {'path': str(adapter), 'selection_sha256': digest(path),
                     'adapter_sha256': selected['adapter_sha256']}


def generation_record(path, prompt, ids, adapter, queries):
    data = read_json(path)
    ordered = sorted(ids, key=lambda qid: (len(queries[qid]['query']), qid))
    settings = {'model': MODEL, 'prompt': prompt, 'examples': demo_messages() if prompt == 'few' else [],
                'instruction': DESIGN['decomp']['prompt'], 'qids': ordered, 'n': 1, 'temperature': None,
                'top_p': None, 'max_new_tokens': DESIGN['decomp']['max_new_tokens'], 'adapter': str(adapter),
                'base_precision': CV_PRECISIONS[prompt]}
    key = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    if data['settings'] != settings or data['key'] != key or set(data['rows']) != {str(qid) for qid in ids}:
        raise ValueError(f'Unexpected generation settings or question IDs at {path}')
    for row in data['rows'].values():
        if (len(row['texts']) != 1 or not isinstance(row['texts'][0], str)
                or type(row['seconds']) not in (int, float) or not isfinite(row['seconds']) or row['seconds'] < 0):
            raise ValueError(f'Expected one timed greedy completion per question at {path}')
    return data


def publish_generation(path, prompt, ids, checkpoint, queries):
    if path.is_file():
        generation_record(path, prompt, ids, checkpoint, queries)
        return
    working = path.with_name(f'{path.stem}_pending.json')
    run_generation(MODEL, prompt, ids, working, adapter=checkpoint, base_precision=CV_PRECISIONS[prompt])
    generation_record(working, prompt, ids, checkpoint, queries)
    working.rename(path)


def training_records(arm, design, lr):
    trial = arm / f'lr_{lr:g}'
    design_path = trial / 'design.json'
    if read_json(design_path) != {**design, 'lr': lr}:
        raise ValueError(f'Training design changed at {trial}')
    status = read_json(trial / 'training.json')
    records = checkpoint_records(trial)
    if (status['status'] != 'complete' or status['design_sha256'] != digest(design_path)
            or status['checkpoints'] != records or len(records) != EPOCHS
            or status['precision'] != design['precision'] or status['lr'] != lr):
        raise ValueError(f'Missing or inconsistent training results at {trial}')
    return trial, records, digest(trial / 'training.json')


def validate_checkpoint(trial, point, lr, training_hash, design, heldout, queries, ranker, batch_size=None):
    epoch = point['epoch']
    checkpoint = (trial / point['relative_path']).resolve()
    raw_path = trial / f'heldout_epoch_{epoch}_raw.json'
    output = trial / f'heldout_epoch_{epoch}.json'
    prompt = design['prompt']
    generation_wall = 0.0
    if batch_size is not None and not output.exists():
        began = perf_counter()
        publish_generation(raw_path, prompt, heldout, checkpoint, queries)
        generation_wall = perf_counter() - began
    raw = generation_record(raw_path, prompt, heldout, checkpoint, queries)
    ranker_path, ranker_signature = ranker
    signature = {'lr': lr, 'precision': design['precision'], 'epoch': epoch,
                 'step': point['step'], 'path': str(checkpoint), 'adapter_sha256': point['adapter_sha256'],
                 'raw_sha256': digest(raw_path), 'training_sha256': training_hash, 'reranker': ranker_signature,
                 'question_ids': heldout, 'criterion': CRITERION}
    if output.exists() or batch_size is None:
        result = read_json(output)
        if (any(result[key] != value for key, value in signature.items())
                or [row['qid'] for row in result['rows']] != heldout or result['metrics']['n'] != len(heldout)
                or result['complete@10'] != result['metrics']['complete@10']):
            raise ValueError(f'Held-out results do not match the checkpoint or question IDs at {output}')
        return result

    from rankaware_retrieval import matched_lists
    from rankaware_logits import score_pairs

    began = perf_counter()
    with matched_lists() as builder:
        bundles = builder.build_many((qid, raw['rows'][str(qid)]['texts'][0]) for qid in heldout)
        chunks = builder.retrieval.chunks
        candidate_gpu_seconds = builder.retrieval.gpu_seconds
    candidate_wall_seconds = perf_counter() - began
    for bundle in bundles:
        bundle['split_seconds'] = raw['rows'][str(bundle['qid'])]['seconds']
    if [bundle['qid'] for bundle in bundles] != heldout:
        raise ValueError('Candidate bundles must exactly match held-out question IDs in fold order')
    pairs = dict.fromkeys(pair for bundle in bundles for pair in bundle_pairs(bundle))
    scores, runtime = score_pairs(pairs, chunks, checkpoint=ranker_path, batch_size=batch_size)
    measured = score_heldout(bundles, chunks, queries, scores)
    result = {**signature, **measured, 'complete@10': measured['metrics']['complete@10'], 'runtime': runtime,
              'candidate_job_wall_seconds': candidate_wall_seconds,
              'candidate_gpu_seconds': candidate_gpu_seconds, 'generation_job_wall_seconds': generation_wall,
              'generation_batch_seconds': sum(row['seconds'] for row in raw['rows'].values()),
              'generation_peak_vram_gib': raw['peak_vram_gib']}
    save_result(output, result)
    print(f'Held-out epoch {epoch}, {trial.name}: {result["complete@10"]:.2%} complete@10', flush=True)
    return result


def select_checkpoint(arm, design, fold, queries, batch_size=None):
    heldout = fold['heldout']
    if set(heldout).intersection(fold['test']):
        raise ValueError('Outer-test question appeared in the checkpoint selection pool')
    ranker = selected_reranker(design['fold'], heldout)
    trials = []
    records = [(lr, *training_records(arm, design, lr)) for lr in LEARNING_RATES]
    for lr, trial, points, training_hash in records:
        for point in points:
            result = validate_checkpoint(trial, point, lr, training_hash, design, heldout, queries, ranker, batch_size)
            path = trial / f"heldout_epoch_{point['epoch']}.json"
            keys = ('lr', 'precision', 'epoch', 'step', 'path', 'adapter_sha256', 'complete@10', 'metrics',
                    'runtime', 'generation_batch_seconds', 'candidate_job_wall_seconds', 'generation_peak_vram_gib',
                    'generation_job_wall_seconds', 'candidate_gpu_seconds')
            trials.append({**{key: result[key] for key in keys}, 'heldout_sha256': digest(path)})
    chosen = max(trials, key=lambda row: (row['complete@10'], -row['epoch'], -row['lr']))
    payload = {'fold': design['fold'], 'prompt': design['prompt'], 'criterion': CRITERION, 'tie_break': TIE_BREAK,
               'folds_sha256': design['folds_sha256'], 'pairs_sha256': design['pairs_sha256'],
               'question_ids': heldout, 'reranker': ranker[1], 'trials': trials, 'selected': chosen}
    output = arm / 'selection.json'
    if batch_size is not None:
        save_result(output, payload)
    elif read_json(output) != payload:
        raise ValueError(f'Selected checkpoint does not match the held-out-only criterion at {output}')
    return chosen


def test_splits(arm, design, fold, queries, *, generate=False):
    chosen = select_checkpoint(arm, design, fold, queries)
    checkpoint = Path(chosen['path'])
    prompt, ids = design['prompt'], fold['test']
    raw_path = arm / 'test_trained.json'
    output = arm / 'test_provenance.json'
    if generate and not output.exists():
        publish_generation(raw_path, prompt, ids, checkpoint, queries)
    raw = generation_record(raw_path, prompt, ids, checkpoint, queries)
    provenance = {'fold': design['fold'], 'prompt': prompt, 'folds_sha256': design['folds_sha256'],
                  'selection_sha256': digest(arm / 'selection.json'), 'raw_sha256': digest(raw_path),
                  'adapter_sha256': chosen['adapter_sha256'], 'epoch': chosen['epoch'], 'lr': chosen['lr'],
                  'question_count': len(ids), 'generation_batch_seconds': sum(row['seconds'] for row in raw['rows'].values()),
                  'generation_peak_vram_gib': raw['peak_vram_gib']}
    if generate:
        save_result(output, provenance)
    elif read_json(output) != provenance:
        raise ValueError(f'Test generation does not match its saved provenance at {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('validate', 'train', 'validate-checkpoint', 'select', 'generate', 'audit'))
    parser.add_argument('--fold', required=True, choices=FOLDS)
    parser.add_argument('--prompt', required=True, choices=CV_PRECISIONS)
    parser.add_argument('--lr', type=float, choices=LEARNING_RATES)
    parser.add_argument('--epoch', type=int, choices=(1, 2, 3))
    parser.add_argument('--batch-size', type=int, default=192, help='Pair batch size for held-out reranking')
    args = parser.parse_args()
    if args.lr is not None and args.action not in ('train', 'validate-checkpoint'):
        parser.error('--lr applies to train and validate-checkpoint')
    if args.action == 'validate-checkpoint' and (args.lr is None or args.epoch is None):
        parser.error('validate-checkpoint requires --lr and --epoch')
    if (args.epoch is not None and args.action != 'validate-checkpoint') or args.batch_size < 1:
        parser.error('--epoch applies to validate-checkpoint and --batch-size must be positive')

    queries = load_queries()
    folds_path = CV / 'folds.json'
    fold = verified_cv_fold(read_json(folds_path), args.fold, queries)
    arm = OUT / args.fold / f'{MODEL}_{args.prompt}'
    pairs_path = arm / 'pairs.json'
    rows, qids = preference_rows(read_json(pairs_path), fold, args.prompt, queries)
    design = training_design(args.fold, args.prompt, digest(pairs_path), digest(folds_path), qids)
    if args.action == 'train':
        for lr in (args.lr,) if args.lr is not None else LEARNING_RATES:
            fit_trial(arm, design, rows, lr)
    elif args.action == 'validate-checkpoint':
        trial, points, training_hash = training_records(arm, design, args.lr)
        ranker = selected_reranker(args.fold, fold['heldout'])
        validate_checkpoint(trial, points[args.epoch - 1], args.lr, training_hash, design,
                            fold['heldout'], queries, ranker, args.batch_size)
    elif args.action == 'select':
        winner = select_checkpoint(arm, design, fold, queries, args.batch_size)
        print(f'Selected LR {winner["lr"]:g}, epoch {winner["epoch"]}, {winner["complete@10"]:.2%} complete@10',
              flush=True)
    elif args.action in ('generate', 'audit'):
        test_splits(arm, design, fold, queries, generate=args.action == 'generate')
    print(f'{args.fold} {args.prompt} {args.action} verified {len(rows):,} train-only pairs', flush=True)


if __name__ == '__main__':
    main()
