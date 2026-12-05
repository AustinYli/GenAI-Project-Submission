"""Score and select Stage 1 reranker checkpoints on each fold's validation questions."""

import argparse
from collections import Counter
from hashlib import file_digest
from pathlib import Path
import random
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

from stage0_builder import CAP, CV, OUT, select
from common.data import gold_facts, load_chunks, load_json, load_queries
from common.metrics import all_metrics
from hybrid_claims.llm_generate import write_json
from hybrid_claims.split_training_cv_metrics import gold_articles, validate_folds


FOLDS = ('fold_1', 'fold_2')
VARIANTS = {'dpo_01': 0.1, 'dpo_10': 1.0, 'bt': None}
EPOCHS = (1, 2)
METRICS = ('complete@10', 'complete@6', 'recall@10', 'Hits@4', 'Hits@10', 'MAP@10', 'MRR@10')
CRITERION = 'Held-out complete@10 for few-shot DPO splitting with C and top-up'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def save_once(path, data):
    if path.exists():
        if load_json(path) != data:
            raise ValueError(f'Existing selection artifact differs from the frozen result at {path}')
    else:
        write_json(path, data)


def save_markdown_once(path, report):
    if path.exists():
        if path.read_text(encoding='utf-8') != report:
            raise ValueError(f'Existing Stage 1 report differs at {path}')
    else:
        path.write_text(report, encoding='utf-8')


def validate_source(folder, name, fold):
    path = folder / 'training_candidates.json'
    source = load_json(path)
    if source['fold'] != name or 'test_qids' in source:
        raise ValueError(f'{path} has incorrect fold metadata or contains outer-test IDs')
    ordinary_ids = set(fold['train'] + fold['heldout'])
    if ordinary_ids.intersection(fold['test']):
        raise ValueError(f'Outer-test question appears in train or held-out for {name}')
    for part in ('train', 'heldout'):
        if [row['qid'] for row in source[part]] != fold[part]:
            raise ValueError(f'{path} does not match the exact {part} question IDs for {name}')

    raw_path = folder / 'stage1_few_dpo_train_heldout.json'
    raw = load_json(raw_path)
    settings = raw['settings']
    if (len(settings['qids']) != len(ordinary_ids) or set(settings['qids']) != ordinary_ids
            or raw['rows'].keys() != {str(qid) for qid in ordinary_ids}):
        raise ValueError(f'{raw_path} does not match the exact train and held-out question IDs for {name}')
    if (settings['adapter'] != source['splitter_adapter'] or settings['model'] != '3b'
            or settings['prompt'] != 'few' or settings['base_precision'] != 'nf4'
            or settings['n'] != 1 or settings['temperature'] is not None or settings['top_p'] is not None):
        raise ValueError(f'{raw_path} did not use the selected few-shot splitter')
    original = load_json(CV / name / '3b_few' / 'selection.json')['selected']
    if Path(settings['adapter']).resolve() != Path(original['path']).resolve() or original['precision'] != 'nf4':
        raise ValueError(f'{raw_path} points to a splitter outside the matching fold selection')
    return source, digest(path)


def validate_trials(folder, name, fold):
    allowed = set(fold['train'])
    folds_hash = digest(CV / 'folds.json')
    groups_path = folder / 'groups.json'
    groups = load_json(groups_path)
    groups_hash = digest(groups_path)
    training_ids = sorted({row['qid'] for row in groups['groups']})
    if groups['fold'] != name or set(groups['train_qids']) != allowed or not set(training_ids) <= allowed:
        raise ValueError(f'{groups_path} contains non-training questions or invalid fold information')
    for variant in VARIANTS:
        trial_dir = folder / variant
        design = load_json(trial_dir / 'design.json')
        result = load_json(trial_dir / 'trial.json')
        if (design['fold'] != name or design['variant'] != variant or not training_ids
                or design['training_qids'] != training_ids or result['training_qids'] != training_ids
                or result['groups_sha256'] != groups_hash or design['groups_sha256'] != groups_hash
                or design['beta'] != VARIANTS[variant] or not result['complete']
                or design['folds_sha256'] != folds_hash or result['folds_sha256'] != folds_hash):
            raise ValueError(f'{trial_dir} has invalid fold, training group or question metadata')
    return groups


def bundle_pairs(bundle):
    return dict.fromkeys((text, cid) for text, ids in zip(bundle['texts'], bundle['lists'], strict=True)
                         for cid in ids)


def score_heldout(bundles, chunks, queries, scores):
    builder = SimpleNamespace(retrieval=SimpleNamespace(chunks=chunks))
    logits = {pair: record[0] for pair, record in scores.items()}
    results, retrieved, gold = [], [], []
    for bundle in bundles:
        qid = bundle['qid']
        before = perf_counter()
        ids, topped_up = select(builder, bundle, 'C', True, logits, k=10)
        selection_seconds = perf_counter() - before
        if (len(ids) != 10 or len(set(ids)) != 10 or any(not 0 <= cid < len(chunks) for cid in ids)
                or max(Counter(chunks[cid]['article_id'] for cid in ids).values()) > CAP):
            raise ValueError(f'Invalid held-out context for question {qid}')
        pair_keys = bundle_pairs(bundle)
        results.append({'qid': qid, 'ids@10': ids, 'ids@6': ids[:6], 'pairs': len(pair_keys),
                        'topup@10': topped_up, 'topup@6': max(0, topped_up - 4),
                        'split_seconds': bundle['split_seconds'], 'candidate_seconds': bundle['candidate_seconds'],
                        'reranker_seconds': sum(scores[pair][1] for pair in pair_keys),
                        'selection_seconds': selection_seconds})
        retrieved.append([chunks[cid]['text'] for cid in ids])
        gold.append(gold_facts(queries[qid]))

    measured = all_metrics(retrieved, gold, ks=(10, 6))
    timings = ('split_seconds', 'candidate_seconds', 'reranker_seconds', 'selection_seconds')
    return {'rows': results, 'metrics': {key: measured[key] for key in ('n', *METRICS)},
            'topup_counts': {str(k): sum(row[f'topup@{k}'] > 0 for row in results) for k in (10, 6)},
            'mean_seconds': {key: fmean(row[key] for row in results) for key in timings}}


def choose_checkpoints(trials):
    expected = {(variant, epoch) for variant in VARIANTS for epoch in EPOCHS}
    found = {(trial['variant'], trial['epoch']) for trial in trials}
    if found != expected or len(trials) != len(expected):
        raise ValueError('Expected both epochs for each DPO beta and the Bradley–Terry control')

    def preference(trial):
        return trial['metrics']['complete@10'], -trial['epoch'], -(trial['beta'] or 0)

    return {'selected_dpo': max((trial for trial in trials if trial['beta'] is not None), key=preference),
            'selected_bt': max((trial for trial in trials if trial['beta'] is None), key=preference)}


def fingerprint(checkpoint):
    files = [checkpoint / filename for filename in ('adapter_config.json', 'adapter_model.safetensors')]
    if not all(path.is_file() for path in files):
        raise FileNotFoundError(f'Incomplete held-out checkpoint at {checkpoint}')
    return {path.name: digest(path) for path in files}


def evaluate_trial(folder, name, variant, epoch, bundles, source_hash, chunks, queries, pairs, batch_size):
    checkpoint = folder / variant / f'epoch_{epoch}'
    signature = {'fold': name, 'variant': variant, 'beta': VARIANTS[variant], 'epoch': epoch,
                 'adapter': checkpoint.relative_to(OUT).as_posix(), 'adapter_sha256': fingerprint(checkpoint),
                 'candidate_sha256': source_hash, 'question_ids': [row['qid'] for row in bundles]}
    trial_path = checkpoint.parent / f'heldout_epoch_{epoch}.json'
    if trial_path.exists():
        result = load_json(trial_path)
        if any(result[key] != value for key, value in signature.items()):
            raise ValueError(f'Existing held-out scores do not match the checkpoint at {checkpoint}')
        if [row['qid'] for row in result['rows']] != signature['question_ids']:
            raise ValueError(f'Existing held-out scores contain unexpected question IDs at {trial_path}')
        return result

    from stage_logits import score_pairs

    print(f'Scoring {name} {variant} epoch {epoch} on {len(bundles)} held-out questions', flush=True)
    scores, runtime = score_pairs(pairs, chunks, checkpoint=checkpoint, batch_size=batch_size)
    heldout = score_heldout(bundles, chunks, queries, scores)
    result = {**signature, **heldout, 'runtime': runtime}
    save_once(trial_path, result)
    print(f"{name} {variant} epoch {epoch}: {heldout['metrics']['complete@10']:.2%} complete@10", flush=True)
    return result


def disabled_adapter_checks(folder, groups, selection, chunks):
    from stage_logits import base_archived_scores, check_disabled_adapter

    output = folder / 'disabled_adapter.json'
    targets = {key: selection[key] for key in ('selected_dpo', 'selected_bt')}
    design = {key: {field: trial[field] for field in ('adapter', 'adapter_sha256')}
              for key, trial in targets.items()}
    design['groups_sha256'] = digest(folder / 'groups.json')
    design['seed'] = 13
    if output.exists():
        saved = load_json(output)
        if saved['design'] != design or len(saved['pairs']) != 1000 or not all(
            saved['checks'][key]['n'] == 1000 for key in targets
        ):
            raise ValueError(f'Saved disabled-adapter checks differ at {output}')
        return saved

    requested = {(row['query'], cid) for row in groups['groups'] for cid in (row['positive'], *row['negatives'])}
    available = sorted((text, cid) for text, cid, _, _ in base_archived_scores(requested))
    if len(available) < 1000:
        raise ValueError(f'Only {len(available):,} archived logits from Stage 1 training groups in {folder.name}')
    pairs = random.Random(design['seed']).sample(available, 1000)
    checks = {}
    for key, trial in targets.items():
        print(f"Checking {folder.name} {trial['variant']} epoch {trial['epoch']} against 1,000 base logits", flush=True)
        checks[key] = check_disabled_adapter(OUT / trial['adapter'], pairs, chunks)
    result = {'design': design, 'archive_training_pairs_available': len(available), 'pairs': [list(pair) for pair in pairs],
              'checks': checks}
    save_once(output, result)
    return result


def select_fold(name, fold, chunks, queries, batch_size):
    folder = OUT / name
    source, source_hash = validate_source(folder, name, fold)
    groups = validate_trials(folder, name, fold)
    bundles = source['heldout']
    pairs = dict.fromkeys(pair for bundle in bundles for pair in bundle_pairs(bundle))
    results = [evaluate_trial(folder, name, variant, epoch, bundles, source_hash, chunks, queries, pairs, batch_size)
               for variant in VARIANTS for epoch in EPOCHS]
    trials = [{key: val for key, val in result.items() if key != 'rows'} for result in results]
    heldout = {'fold': name, 'criterion': CRITERION, 'question_ids': fold['heldout'], 'trials': trials}
    selection = {**heldout, **choose_checkpoints(trials),
                 'tie_break': 'Earlier epoch, then smaller beta for DPO. Earlier epoch for Bradley–Terry.'}
    save_once(folder / 'heldout_results.json', heldout)
    disabled_adapter_checks(folder, groups, selection, chunks)
    save_once(folder / 'selection.json', selection)
    return selection


def render_selection_report(selections):
    lines = ['# Stage 1 held-out checkpoint selection', '',
             'Each fold selected its own reranker using few-shot DPO sub-queries, per-list reranking, '
             'and the matched top-up rule. The selector verified that the train and held-out IDs matched '
             'the frozen fold and excluded its outer-test IDs. Ties favored the earlier epoch and then '
             'the smaller beta for DPO. The Bradley–Terry control used the same validation metric.', '',
             '| Fold | Loss | Beta | Epoch | Questions | Complete@10 | Complete@6 | Recall@10 | '
             'Hits@4 | Hits@10 | MAP@10 | MRR@10 | Selected |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for result in selections:
        name = result['fold']
        selected = {result[key]['adapter'] for key in ('selected_dpo', 'selected_bt')}
        for trial in result['trials']:
            beta = trial['beta']
            loss = 'DPO' if beta is not None else 'Bradley–Terry'
            beta_cell = f'{beta:g}' if beta is not None else '—'
            metrics = trial['metrics']
            cells = ' | '.join(f'{metrics[key]:.4f}' for key in METRICS)
            chosen = 'Yes' if trial['adapter'] in selected else '—'
            lines.append(f"| {name} | {loss} | {beta_cell} | {trial['epoch']} | {metrics['n']} | {cells} | {chosen} |")
    lines.extend(['', 'Each validation summary links the adapter fingerprint, the exact validation IDs, '
                  'the timing breakdown, and the top-up counts.', ''])
    for result in selections:
        name = result['fold']
        lines.append(f'- [{name} selection]({name}/selection.json) · [Validation summaries]({name}/heldout_results.json)')
    return '\n'.join(lines) + '\n'


def write_selection_report():
    selections = [load_json(OUT / name / 'selection.json') for name in FOLDS]
    report = render_selection_report(selections)
    path = OUT / 'STAGE1_SELECTION.md'
    save_markdown_once(path, report)
    return path


def write_stage1_report():
    selection_report = write_selection_report()
    lines = ['# Stage 1 reranker training and validation', '',
             'Both folds trained LoRA adapters for two DPO betas and the Bradley–Terry control. '
             'The pretrained Qwen2.5-3B few-shot splitter used its selected adapter for the corresponding fold '
             'to generate splits on that fold’s training and held-out questions. All three objectives used '
             'the same preference groups within a fold. The reranker and splitter selected their checkpoints '
             'on the same fold-local held-out questions. The outer test questions were reserved for later '
             'evaluation. IDs and file hashes were checked before selection.', '',
             '| Fold | Training questions | Held-out questions | Lists | Usable lists | Preference groups | '
             'Positive–negative pairs | Groups with repeated negatives |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    costs, checks, picks = [], [], []
    for name in FOLDS:
        folder = OUT / name
        candidates = load_json(folder / 'training_candidates.json')
        groups = load_json(folder / 'groups.json')
        selection = load_json(folder / 'selection.json')
        disabled = load_json(folder / 'disabled_adapter.json')
        counts = groups['counts']
        costs.append({'fold': name, 'generation': candidates['generation_batch_seconds'],
                      'candidate_preparation': candidates['candidate_job_wall_seconds'],
                      'base_scoring': groups['cache_runtime']['gpu_job_wall_seconds'],
                      'training': sum(load_json(folder / variant / 'trial.json')['seconds'] for variant in VARIANTS),
                      'heldout_scoring': sum(row['runtime']['gpu_job_wall_seconds'] for row in selection['trials']),
                      'disabled_checks': sum(row['gpu_job_wall_seconds'] for row in disabled['checks'].values())})
        n_pairs = counts['hard_negative_draws'] + counts['random_negative_draws']
        lines.append(f"| {name} | {len(candidates['train']):,} | {len(candidates['heldout']):,} | {counts['lists']:,} | "
                     f"{counts['usable_lists']:,} | {counts['groups']:,} | {n_pairs:,} | "
                     f"{counts.get('groups_with_repeated_negatives', 0):,} |")
        for key, objective in (('selected_dpo', 'DPO'), ('selected_bt', 'Bradley–Terry')):
            row = disabled['checks'][key]
            selected = selection[key]
            checks.append(f"| {name} | {objective} | {row['n']:,} | {row['absolute_tolerance']:.3f} | "
                          f"{row['regrouped_max_absolute_error']:.6f} | {row['original_batch_replays']:,} | "
                          f"{row['max_absolute_error']:.6f} | {row['mean_absolute_error']:.6f} | "
                          f"{row['same_batch_model_max_error']:.6f} |")
            beta = f"{selected['beta']:g}" if selected['beta'] is not None else '—'
            picks.append(f"| {name} | {objective} | {beta} | {selected['epoch']} | "
                         f"{selected['metrics']['complete@10']:.2%} | [{selected['variant']}]({selected['adapter']}) |")
    lines.extend(['', 'When a list had fewer than four eligible negatives, hard ranks cycled and the '
                  'random draw used the eligible set once there were no unused negatives. The table counts '
                  'each negative draw, including repeats.', '',
                  'Training shuffled candidate lists with a fixed seed and grouped their examples into '
                  'effective batches of 32. Within a microbatch, repeated query–chunk pairs shared one '
                  'forward pass and its dropout sample. The optimizer still received the contribution of '
                  'each occurrence. The trainer started at eight groups per microbatch and could increase '
                  'to 16 if GPU memory allowed. Checkpoint metadata records the FP16 scaler’s skipped steps.', '',
                  '## Selected checkpoints', '',
                  '| Fold | Objective | Beta | Epoch | Held-out complete@10 | Adapter |',
                  '|---|---|---:|---:|---:|---|', *picks, '',
                  'The validation table includes all 12 candidates and the full retrieval metrics. '
                  f'[{selection_report.stem}]({selection_report.name})', '',
                  '## Disabled adapter check', '',
                  'Seed 13 sampled 1,000 distinct archived base-reranker pairs from each fold’s training groups. '
                  'Each selected adapter was disabled and compared with a bare model on identical FP16 batches. '
                  'The first archive comparison used regrouped batches and exceeded the 0.030 tolerance. '
                  'Pairs over that tolerance were rerun in their original archived batches using recorded '
                  'insertion order and batch timing. The archive tolerance stayed at 0.030.', '',
                  '| Fold | Objective | Pairs | FP16 absolute tolerance | Archive max before replay | '
                  'Pairs replayed | Archive max after replay | Archive mean after replay | Bare model max |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|', *checks, '',
                  '## Recorded timing', '',
                  '| Fold | Splitter generation (s) | Candidate preparation (s) | Base scoring (s) | '
                  'Training (s) | Held-out scoring (s) | Disabled checks (s) | Timed GPU work (h) |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|'])
    total = 0
    gpu_columns = ('generation', 'base_scoring', 'training', 'heldout_scoring', 'disabled_checks')
    for row in costs:
        gpu_hours = sum(row[key] for key in gpu_columns) / 3600
        total += gpu_hours
        displayed = ('generation', 'candidate_preparation', *gpu_columns[1:])
        values = ' | '.join(f'{row[key]:.1f}' for key in displayed)
        lines.append(f"| {row['fold']} | {values} | {gpu_hours:.3f} |")
    lines.extend(['', f'Recorded Stage 1 GPU work totaled **{total:.3f} hours**. Candidate preparation is shown '
                  'separately because its log combines cache access, CPU retrieval, and any BGE inference. '
                  'Recorded times account for completed work with saved timing data. An interruption '
                  'discarded part of fold 1’s second Bradley–Terry epoch. The log reached 10,912 of 20,155 '
                  'groups at 5.2 groups per second, about 35 minutes of additional work. The resumed run '
                  'restarted that epoch from the saved epoch 1 adapter, optimizer, and RNG state. '
                  '[Interrupted run log](stage1_run.log)', '',
                  '[Fold 1 checks](fold_1/disabled_adapter.json) · [Fold 2 checks](fold_2/disabled_adapter.json) · '
                  '[Fold 1 selection](fold_1/selection.json) · [Fold 2 selection](fold_2/selection.json)', ''])
    path = OUT / 'STAGE1_REPORT.md'
    save_markdown_once(path, '\n'.join(lines))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=FOLDS)
    parser.add_argument('--batch-size', type=int, default=192)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not args.report_only:
        queries, chunks = load_queries(), load_chunks()
        folds = validate_folds(load_json(CV / 'folds.json'), gold_articles(queries))
        for name in (args.fold,) if args.fold else FOLDS:
            select_fold(name, folds[name], chunks, queries, args.batch_size)
    if all((OUT / name / 'selection.json').exists() for name in FOLDS):
        print(f'Saved {write_stage1_report()}', flush=True)
    elif args.report_only:
        parser.error('Both fold selections are required for the validation report')


if __name__ == '__main__':
    main()
