"""Select GRPO adapters on held-out system C and generate fold-local test splits."""

import argparse
from math import fsum, isfinite
from pathlib import Path
import sys

from grpo_train import CV, FOLDS, MODELS, OUT, RATES, ROOT, digest, fingerprint, load_json, publish


sys.path.insert(0, str(ROOT / 'outputs' / 'reranker' / 'grpo'))

from common.data import load_queries
from grpo_evaluate import score_heldout, selection_records
from grpo_reward import MatchedRetrieval
from hybrid_claims.split_training_cv_metrics import raw_greedy
from hybrid_claims.split_training_dpo import verified_cv_fold
from hybrid_claims.split_training_generation import run_generation
from stage0_builder import StageLists


EPOCHS = (1, 2)


def verified_checkpoint(fold, lr, epoch, splits):
    trial = OUT / fold / f'lr_{lr:g}'
    summary = load_json(trial / 'trial.json')
    design = load_json(trial / 'design.json')
    if (summary['fold'] != fold or summary['lr'] != lr or summary['epochs_done'] != len(EPOCHS)
            or summary['design_sha256'] != digest(trial / 'design.json') or summary['train_qids'] != splits['train']
            or design['train_qids'] != splits['train'] or design['folds_sha256'] != digest(CV / 'folds.json')
            or set(summary['train_qids']) & set(splits['heldout'] + splits['test'])):
        raise ValueError(f'Trial did not use the exact train-only pool at {trial}')
    selected = summary['checkpoints'][epoch - 1]
    checkpoint = (OUT / selected['path']).resolve()
    if (selected['epoch'] != epoch or checkpoint != trial / f'epoch_{epoch}'
            or selected['sha256'] != fingerprint(checkpoint)):
        raise ValueError(f'Checkpoint digest does not match training at {checkpoint}')
    return trial, selected, checkpoint


def greedy(path, qids, checkpoint, *, generate):
    if generate and not path.is_file():
        import torch

        ref = ROOT / 'cache/hf/hub/models--Qwen--Qwen2.5-3B-Instruct/refs/main'
        if ref.read_text(encoding='utf-8').strip() != MODELS['3b'][1]:
            raise ValueError('The frozen greedy generator must resolve to the GRPO base revision')
        torch.cuda.set_per_process_memory_fraction(0.92)
        pending = path.with_name(f'{path.stem}_pending.json')
        run_generation('3b', 'few', qids, pending, adapter=checkpoint, base_precision='nf4')
        raw_greedy(pending, qids, '3b_few', 'nf4', checkpoint)
        pending.rename(path)
    official = raw_greedy(path, qids, '3b_few', 'nf4', checkpoint)
    saved = load_json(path)
    timings = {int(qid): row['seconds'] for qid, row in saved['rows'].items()}
    if any(not isfinite(time) or time < 0 for time in timings.values()):
        raise ValueError(f'Invalid generation timing at {path}')
    return {qid: (raw, timings[qid]) for qid, raw in official.items()}, saved['peak_vram_gib']


def heldout_score(fold, lr, epoch, splits, *, generate=False):
    trial, chosen, checkpoint = verified_checkpoint(fold, lr, epoch, splits)
    qids = splits['heldout']
    raw = trial / f'heldout_epoch_{epoch}_raw.json'
    result_path = trial / f'heldout_epoch_{epoch}.json'
    outputs, peak = greedy(raw, qids, checkpoint, generate=generate and not result_path.is_file())
    identity = {'fold': fold, 'lr': lr, **chosen, 'question_ids': qids, 'raw_sha256': digest(raw),
                'trial_sha256': digest(trial / 'trial.json'), 'generation_peak_vram_gib': peak,
                'generation_batch_seconds': fsum(seconds for _, seconds in outputs.values())}
    if result_path.is_file() or not generate:
        result = load_json(result_path)
        if (any(result[key] != val for key, val in identity.items()) or [row['qid'] for row in result['rows']] != qids
                or result['complete@10'] != result['metrics']['complete@10']):
            raise ValueError(f'Saved rankings do not match the fold and checkpoint at {result_path}')
    else:
        with MatchedRetrieval() as retrieval:
            result = score_heldout(fold, outputs, StageLists(retrieval=retrieval))
        result = {**identity, **result, 'complete@10': result['metrics']['complete@10']}
        publish(result_path, result)
    print(f"{fold} LR {lr:g}, epoch {epoch}, held-out complete@10 {result['complete@10']:.2%}", flush=True)
    return {key: value for key, value in result.items() if key not in ('rows', 'question_ids')}


def select_fold(fold, splits):
    trials = [heldout_score(fold, lr, epoch, splits) for lr in RATES for epoch in EPOCHS]
    chosen = max(trials, key=lambda row: (row['complete@10'], -row['epoch'], -row['lr']))
    result = {'fold': fold, 'question_ids': splits['heldout'], 'folds_sha256': digest(CV / 'folds.json'),
              'criterion': 'Held-out complete@10 under C with the selected Stage 1 DPO reranker',
              'tie_break': 'Earlier epoch, then smaller learning rate', 'selected': chosen, 'trials': trials}
    publish(OUT / fold / 'selection.json', result)
    print(f"{fold} selected LR {chosen['lr']:g}, epoch {chosen['epoch']} by held-out complete@10", flush=True)


def generate_test(fold, folds):
    selections = selection_records(folds, digest(CV / 'folds.json'))
    for name in FOLDS:
        trials = [heldout_score(name, lr, epoch, folds[name]) for lr in RATES for epoch in EPOCHS]
        if trials != selections[name]['trials']:
            raise ValueError(f'Selection is incompatible with the original held-out results for {name}')
    selected = selections[fold]['selected']
    directory = OUT / fold
    path = directory / 'test_trained.json'
    checkpoint = (OUT / selected['path']).resolve()
    outputs, peak = greedy(path, folds[fold]['test'], checkpoint, generate=True)
    proof = {'fold': fold, 'selection_sha256': digest(directory / 'selection.json'), 'raw_sha256': digest(path),
             'adapter_sha256': selected['sha256'], 'folds_sha256': digest(CV / 'folds.json'),
             'question_count': len(outputs), 'generation_peak_vram_gib': peak,
             'generation_batch_seconds': fsum(seconds for _, seconds in outputs.values())}
    publish(directory / 'test_provenance.json', proof)
    print(f'{fold} saved {len(outputs):,} out-of-fold greedy test splits', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('score', 'select', 'generate'))
    parser.add_argument('--fold', required=True, choices=FOLDS)
    parser.add_argument('--lr', type=float, choices=RATES)
    parser.add_argument('--epoch', type=int, choices=EPOCHS)
    args = parser.parse_args()
    if args.action == 'score' and (args.lr is None or args.epoch is None):
        parser.error('Checkpoint scoring needs --lr and --epoch')
    if load_json(OUT / 'pilot.json')['passed'] is not True:
        raise ValueError('A passing pilot is required for checkpoint selection and test generation')
    manifest, queries = load_json(CV / 'folds.json'), load_queries()
    folds = {name: verified_cv_fold(manifest, name, queries) for name in FOLDS}
    if args.action == 'score':
        heldout_score(args.fold, args.lr, args.epoch, folds[args.fold], generate=True)
    elif args.action == 'select':
        select_fold(args.fold, folds[args.fold])
    else:
        generate_test(args.fold, folds)


if __name__ == '__main__':
    main()
