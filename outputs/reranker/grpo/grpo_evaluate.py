"""Choose GRPO checkpoints on held-out questions and score the out-of-fold test predictions."""

import argparse
import math
from pathlib import Path
import runpy
from statistics import fmean
import sys
from time import perf_counter

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
TRAINING = ROOT / 'outputs' / 'split_training' / 'grpo'
STAGED = OUT.parent / 'staged'
RANKAWARE = OUT.parent / 'rankaware'
sys.path[:0] = [str(STAGED), str(RANKAWARE), str(TRAINING), str(ROOT)]

from common.data import load_json, load_queries
from evaluate import CUTS, FOLDS, Unit, bundle_pairs, digest, evaluate_rows, matched_inputs, selected_checkpoints
from evaluate_rankaware import archived_unit
from hybrid_claims.llm_generate import DESIGN, write_json
from hybrid_claims.reranker_dpo_c_report import BOOTSTRAPS, BOOTSTRAP_SEED, METRICS
from hybrid_claims.reranker_step1 import MAX_LENGTH, MODEL, REVISION
from hybrid_claims.reranker_step1_report import SPLIT_NAMES, UPSTREAM, evaluation_sets
from hybrid_claims.split_training_cv_metrics import gold_articles, raw_greedy, validate_folds
from stage0_builder import CV, StageLists
from stage1_select import fingerprint, score_heldout as score_staged_heldout
from stage_reports import TIMES, condition, cutoff_cell, describe, interval_cell, paired, score_row, stratum_indexes


FOLD_COUNTS = {'fold_1': (990, 175), 'fold_2': (923, 163)}
LRS = (5e-6, 2e-5)
EPOCHS = (1, 2)
SETTINGS = {'A': 'A, no reranker', 'C': 'C, DPO reranker'}
SYSTEMS = {'rules': 'Rules', 'rankaware': 'Rank-aware few-shot DPO', 'grpo': 'GRPO few-shot'}
COHORTS = {**SPLIT_NAMES, 'no_overlap': 'Pooled questions without a gold training-positive chunk'}
GATE_LABELS = {'reward': 'Batched retrieval and SQLite ranks', 'prefix': 'Shared demonstration prefix KV cache',
               'gradient': 'Shared-prompt training forward'}
STEP_TIMES = ('generation_seconds', 'reward_seconds', 'update_seconds')
CURVE_FIELDS = ('reward', 'drop_rate', 'invalid_rate', 'mean_subquestions', 'mean_completion_tokens')
REFERENCE_RANKS = RANKAWARE / 'rankaware_rankings'
REFERENCE_METRICS = RANKAWARE / 'rankaware_metrics.json'
OVERLAP = RANKAWARE / 'step0_overlap.json'
REPORT = OUT / 'GRPO_REPORT.md'
PILOT = TRAINING / 'pilot.json'
NEW_RANKS = OUT / 'rankings'
CANDIDATES = OUT / 'candidates.json'


def folds_manifest(queries):
    manifest = load_json(CV / 'folds.json')
    folds = validate_folds(manifest, gold_articles(queries))
    for name, counts in FOLD_COUNTS.items():
        if (len(folds[name]['train']), len(folds[name]['heldout'])) != counts:
            raise ValueError(f'Unexpected train or held-out counts for {name}')
    return manifest, folds


def build_bundles(builder, qids, outputs):
    if set(qids) != set(outputs) or not qids or len(qids) != len(outputs):
        raise ValueError('Generated splits must cover exactly the requested questions')
    if any(not isinstance(raw, str) or not math.isfinite(seconds) or seconds < 0
           for raw, seconds in outputs.values()):
        raise ValueError('Generated split text or elapsed time is invalid')
    bundles = builder.build_many((qid, outputs[qid][0]) for qid in qids)
    if [bundle['qid'] for bundle in bundles] != qids:
        raise ValueError('Candidate lists did not preserve frozen question order')
    for bundle in bundles:
        bundle['split_seconds'] = outputs[bundle['qid']][1]
    return bundles


def score_heldout(fold, outputs, builder, *, batch_size=192):
    """Score one checkpoint on its held-out IDs with the original per-list C evaluator."""
    from grpo_logits import score_pairs

    retrieval = builder.retrieval
    _, folds = folds_manifest(retrieval.queries)
    qids = folds[fold]['heldout']
    before = retrieval.gpu_seconds
    bundles = build_bundles(builder, qids, outputs)
    candidate_gpu = retrieval.gpu_seconds - before
    checkpoint = selected_checkpoints(folds)[fold, 'dpo']
    pairs = dict.fromkeys(pair for item in bundles for pair in bundle_pairs(item, 'C'))
    scores, runtime = score_pairs(pairs, retrieval.chunks, checkpoint=checkpoint['path'], batch_size=batch_size)
    heldout = score_staged_heldout(bundles, retrieval.chunks, retrieval.queries, scores)
    if [row['qid'] for row in heldout['rows']] != qids or runtime['requested_pairs'] != len(pairs):
        raise ValueError('Held-out scoring returned different questions or query–chunk pairs')
    return {**heldout, 'runtime': runtime, 'candidate_gpu_seconds': candidate_gpu,
            'reranker': checkpoint['metadata'], 'question_ids': qids}


def reference_inputs():
    old, queries, chunks, folds, frozen = matched_inputs()
    manifest, expected = folds_manifest(queries)
    if folds != expected:
        raise ValueError('Evaluation and training folds differ')
    cohorts = evaluation_sets(queries, manifest)
    qids = cohorts['cv_eligible']
    overlap = load_json(OVERLAP)['cohorts']['cv_eligible']['no_overlap']
    if (overlap['n'] != 501 or len(overlap['qids']) != 501 or len(set(overlap['qids'])) != 501
            or not set(overlap['qids']) <= set(qids)):
        raise ValueError('The existing no-positive overlap cohort is not the frozen 501 IDs')
    positions = stratum_indexes(qids, overlap['qids'], folds)
    if {name: len(ids) for name, ids in positions.items()} != overlap['fold_counts']:
        raise ValueError('No-positive overlap stratum has different fold counts')
    cohorts['no_overlap'] = overlap['qids']
    checkpoints = selected_checkpoints(folds)
    reranker_metrics = runpy.run_path(str(UPSTREAM))['calculate_metrics']
    return old, queries, chunks, folds, frozen, cohorts, checkpoints, reranker_metrics


def scored_rows(rows, name, qids, chunks, queries, calculate):
    if [row['qid'] for row in rows] != qids:
        raise ValueError(f'Ranking coverage is inconsistent for {name}')
    return {row['qid']: score_row(row, 'topup', name, chunks, queries[row['qid']], calculate) for row in rows}


def archived_baselines(state):
    old, queries, chunks, folds, frozen, cohorts, checkpoints, calculate = state
    qids = cohorts['cv_eligible']
    prior = load_json(REFERENCE_METRICS)
    if prior['question_ids'] != qids or tuple(prior['metrics']) != METRICS:
        raise ValueError('Rank-aware reference metrics cover different questions or metric order')
    candidate_path = RANKAWARE / 'rankaware_candidates.json'
    candidates = load_json(candidate_path)['rows']
    if [row['qid'] for row in candidates] != qids:
        raise ValueError('Rank-aware reference candidates cover different questions')
    candidate_hash = digest(candidate_path)
    subqueries = {'rules': {qid: len(old[qid]['rules']['texts']) - 1 for qid in qids},
                  'rankaware': {row['qid']: len(row['systems']['new_few_dpo']['texts']) - 1 for row in candidates}}
    results = {}
    for mode, stage, reranker in (('A', 3, 'none'), ('C', 4, 'dpo')):
        for name, key in (('rules', 'rules'), ('rankaware', 'new_few_dpo')):
            records = {}
            for fold in FOLDS if mode == 'C' else (None,):
                unit = Unit(key, mode, reranker, fold)
                expected = qids if fold is None else folds[fold]['test']
                settings = {'system': key, 'mode': mode, 'reranker': reranker, 'fold': fold,
                            'question_ids': expected, 'candidate_sha256': candidate_hash,
                            'folds_sha256': frozen['folds_sha256'], 'cutoffs': list(CUTS), 'cap': DESIGN['cap']}
                if name == 'rules':
                    rows, provenance = archived_unit(stage, unit, qids, folds, frozen, checkpoints)
                else:
                    path = REFERENCE_RANKS / unit.filename
                    saved = load_json(path)
                    if fold is not None:
                        settings.update(checkpoints[fold, 'dpo']['metadata'])
                    if any(saved['design'].get(field) != value for field, value in settings.items()):
                        raise ValueError(f'Rank-aware archive used different settings at {path}')
                    rows, provenance = saved['rows'], {'sha256': digest(path)}
                if provenance['sha256'] != prior['runtime'][unit.filename]['sha256']:
                    raise ValueError(f'Archived ranking no longer matches the rank-aware report for {unit.filename}')
                records.update(scored_rows(rows, name, expected, chunks, queries, calculate))
            reported = np.array(prior['question_scores'][condition(reranker, key, mode)])
            observed = np.array([records[qid]['metrics'] for qid in qids])
            if not np.array_equal(observed, reported):
                raise ValueError(f'Recounted metrics disagree with the rank-aware report for {name} {mode}')
            results[mode, name] = records
    expected = {('rules', 'cv_eligible'): '0.4789', ('rankaware', 'cv_eligible'): '0.4944',
                ('rules', 'seed13_test'): '0.4746', ('rankaware', 'seed13_test'): '0.4936'}
    for (name, cohort), wanted in expected.items():
        observed = fmean(results['C', name][qid]['metrics'][0] for qid in cohorts[cohort])
        if f'{observed:.4f}' != wanted:
            raise ValueError(f'{name} complete@10 is {observed:.4f} instead of {wanted} on {cohort}')
    print('Saved A and C rankings reproduce all seven metrics on every question. '
          'Pooled C complete@10 is 0.4944 for rank-aware DPO and 0.4789 for rules.', flush=True)
    return results, subqueries


def selection_records(folds, manifest_hash):
    records = {}
    for fold in FOLDS:
        directory = TRAINING / fold
        path = directory / 'selection.json'
        data = load_json(path)
        chosen, trials = data['selected'], data['trials']
        expected = {(lr, epoch) for lr in LRS for epoch in EPOCHS}
        if (data['fold'] != fold or data['question_ids'] != folds[fold]['heldout']
                or data.get('folds_sha256', manifest_hash) != manifest_hash
                or len(trials) != len(expected) or {(row['lr'], row['epoch']) for row in trials} != expected
                or chosen != max(trials, key=lambda row: (row['complete@10'], -row['epoch'], -row['lr']))):
            raise ValueError(f'Checkpoint selection does not match the frozen held-out rule in {path}')
        for row in trials:
            checkpoint = (TRAINING / row['path']).resolve()
            if not checkpoint.is_relative_to(directory) or row['sha256'] != fingerprint(checkpoint):
                raise ValueError(f'Checkpoint {checkpoint} does not match its saved adapter hash')
        for lr in LRS:
            trial_dir = directory / f'lr_{lr:g}'
            trial = load_json(trial_dir / 'trial.json')
            if (trial['fold'] != fold or trial['lr'] != lr or trial['epochs_done'] != len(EPOCHS)
                    or sorted(trial['train_qids']) != sorted(folds[fold]['train'])
                    or set(trial['train_qids']) & set(folds[fold]['test'])
                    or trial['design_sha256'] != digest(trial_dir / 'design.json')):
                raise ValueError(f'Unexpected GRPO training data or epochs for {fold} LR {lr}')
            expected_checkpoints = [{key: row[key] for key in ('epoch', 'path', 'sha256')}
                                    for row in trials if row['lr'] == lr]
            if trial['checkpoints'] != sorted(expected_checkpoints, key=lambda row: row['epoch']):
                raise ValueError(f'Checkpoint selection does not cover trained epochs for {fold} LR {lr}')
        records[fold] = data
    return records


def test_outputs(folds, selections):
    # All held-out selections are validated before any saved test completion is opened.
    outputs, signatures = {}, {}
    for fold in FOLDS:
        directory = TRAINING / fold
        chosen = selections[fold]['selected']
        checkpoint = (TRAINING / chosen['path']).resolve()
        selection = directory / 'selection.json'
        raw = directory / 'test_trained.json'
        proof = directory / 'test_provenance.json'
        signatures[fold] = {'selection_sha256': digest(selection), 'raw_sha256': digest(raw),
                            'adapter_sha256': chosen['sha256'], 'provenance_sha256': digest(proof)}
        provenance = load_json(proof)
        if (any(provenance.get(key) != val for key, val in signatures[fold].items() if key != 'provenance_sha256')
                or provenance['folds_sha256'] != digest(CV / 'folds.json')
                or provenance['question_count'] != len(folds[fold]['test'])):
            raise ValueError(f'Test artifact does not match the selected adapter in {proof}')
        if set(outputs) & set(folds[fold]['test']):
            raise ValueError(f'Questions appear in multiple outer test folds at {fold}')
        predictions = raw_greedy(raw, folds[fold]['test'], '3b_few', 'nf4', checkpoint)
        rows = load_json(raw)['rows']
        if not math.isclose(sum(row['seconds'] for row in rows.values()), provenance['generation_batch_seconds']):
            raise ValueError(f'Test generation timing differs from its provenance in {proof}')
        outputs.update({qid: (text, rows[str(qid)]['seconds']) for qid, text in predictions.items()})
    return outputs, signatures


def test_bundles(qids, outputs, design, old, chunks):
    from grpo_reward import MatchedRetrieval

    if CANDIDATES.is_file():
        saved = load_json(CANDIDATES)
        if saved['design'] != design:
            raise ValueError('Saved test candidates use different data or checkpoint inputs')
    else:
        began = perf_counter()
        with MatchedRetrieval() as retrieval:
            bundles = build_bundles(StageLists(retrieval=retrieval), qids, outputs)
            gpu_seconds = retrieval.gpu_seconds
        saved = {'design': design, 'rows': bundles,
                 'runtime': {'gpu_seconds': gpu_seconds, 'wall_seconds': perf_counter() - began}}
        write_json(CANDIDATES, saved)
    bundles = saved['rows']
    if [row['qid'] for row in bundles] != qids:
        raise ValueError('Saved GRPO candidates cover different questions')
    for item in bundles:
        reference = old[item['qid']]['rules']
        if (len(item['texts']) != len(item['lists']) or item['texts'][0] != reference['texts'][0]
                or item['lists'][0] != reference['lists'][0] or item['backfill'] != reference['backfill']
                or item['fallback'] and item['lists'] != reference['lists']
                or any(len(ids) != DESIGN['extra_depth'] or len(ids) != len(set(ids))
                       or any(type(cid) is not int or not 0 <= cid < len(chunks) for cid in ids)
                       for ids in item['lists'][1:])):
            raise ValueError(f"GRPO candidates changed the matched protocol for question {item['qid']}")
    return {row['qid']: row for row in bundles}, saved['runtime']


def new_rankings(bundles, folds, queries, chunks, checkpoints, calculate, batch_size):
    from grpo_logits import score_pairs

    ranked, runtime = {}, {}
    cache_hash = digest(CANDIDATES)
    for mode in SETTINGS:
        records = {}
        for fold in FOLDS:
            qids = folds[fold]['test']
            inputs = [bundles[qid] for qid in qids]
            checkpoint = checkpoints[fold, 'dpo'] if mode == 'C' else {'path': None, 'metadata': {}}
            scorer = {'name': MODEL, 'revision': REVISION, 'dtype': 'float16', 'max_length': MAX_LENGTH}
            design = {'fold': fold, 'mode': mode, 'question_ids': qids, 'candidate_sha256': cache_hash,
                      'cap': DESIGN['cap'], 'cutoffs': list(CUTS), 'reranker': scorer if mode == 'C' else None,
                      **checkpoint['metadata']}
            path = NEW_RANKS / f'{fold}_{mode}.json'
            pairs = dict.fromkeys(pair for bundle in inputs for pair in bundle_pairs(bundle, mode))
            if path.is_file():
                saved = load_json(path)
                if saved['design'] != design:
                    raise ValueError(f'Saved rankings use different inputs at {path}')
            else:
                print(f'Ranking {len(qids):,} questions from {fold} with system {mode}', flush=True)
                if pairs:
                    scores, cost = score_pairs(pairs, chunks, checkpoint=checkpoint['path'], batch_size=batch_size)
                else:
                    scores, cost = {}, {'requested_pairs': 0, 'new_pairs': 0, 'archived_pairs': 0,
                                        'staged_pairs': 0, 'gpu_job_wall_seconds': 0.0}
                rows = evaluate_rows(inputs, queries, chunks, mode, ['topup'], scores)
                saved = {'design': design, 'rows': rows, 'runtime': cost}
                if path.exists():
                    raise FileExistsError(f'Another process published {path}')
                write_json(path, saved)
            cost = saved['runtime']
            if (len(pairs) != cost['requested_pairs']
                    or cost['requested_pairs'] != sum(cost[k] for k in ('new_pairs', 'archived_pairs', 'staged_pairs'))
                    or not math.isfinite(cost['gpu_job_wall_seconds']) or cost['gpu_job_wall_seconds'] < 0):
                raise ValueError(f'Invalid reranker pair or timing accounting at {path}')
            records.update(scored_rows(saved['rows'], 'grpo', qids, chunks, queries, calculate))
            runtime[path.name] = {**cost, 'sha256': digest(path)}
        ranked[mode, 'grpo'] = records
    return ranked, runtime


def summarize(ranked, subqueries, cohorts, folds):
    qids = cohorts['cv_eligible']
    arrays = {key: np.array([records[qid]['metrics'] for qid in qids]) for key, records in ranked.items()}
    panels = {}
    for name, ids in cohorts.items():
        order = stratum_indexes(qids, ids, folds)
        systems, comparisons = {}, []
        for mode in SETTINGS:
            for system in SYSTEMS:
                system_rows = [ranked[mode, system][qid] for qid in ids]
                systems[f'{mode}/{system}'] = {**describe(system_rows),
                                              'mean_subqueries': fmean(subqueries[system][qid] for qid in ids)}
            for baseline in ('rankaware', 'rules'):
                comparisons.append({'mode': mode, 'baseline': baseline,
                                    'metrics': paired(arrays[mode, 'grpo'], arrays[mode, baseline], order)})
        panels[name] = {'n': len(ids), 'fold_counts': {fold: len(rows) for fold, rows in order.items()},
                        'systems': systems, 'paired95': comparisons}
    return panels, {f'{mode}/{system}': array.tolist() for (mode, system), array in arrays.items()}


def pilot_inputs():
    pilot = load_json(PILOT)
    fold = pilot['fold']
    before, after = (pilot[key] for key in ('heldout_before', 'heldout_after'))
    _, folds = folds_manifest(load_queries())
    if (fold != 'fold_1' or len(pilot['pool_qids']) != 300 or len(set(pilot['pool_qids'])) != 300
            or not set(pilot['pool_qids']) <= set(folds[fold]['train']) or pilot['lr'] != 2e-5
            or pilot['epochs'] != 1 or type(pilot['passed']) is not bool
            or pilot['passed'] != (after['reward'] > before['reward'])
            or any(row['question_count'] != len(folds[fold]['heldout']) for row in (before, after))):
        raise ValueError('The saved pilot does not match its prescribed fold, reward gate or question count')
    return pilot


def heading_number(value):
    if type(value) is float:
        return f'{value:.5g}'
    return str(value).replace('|', '\\|').replace('\n', ' ')


def numeric_table(rows, prefix):
    fields = list(dict.fromkeys(key for _, row in rows for key, value in row.items()
                               if value is None or type(value) in (int, float, bool)))
    if not fields:
        return []
    lines = [f"| {prefix} | {' | '.join(key.replace('_', ' ') for key in fields)} |",
             '|---|' + '---:|' * len(fields)]
    for label, row in rows:
        values = ' | '.join(heading_number(row[key]) if row.get(key) is not None else '—' for key in fields)
        lines.append(f'| {label} | {values} |')
    return lines


def trial_curves(trials, *, pilot=False):
    rows, timings, updates = [], [], []
    for trial in trials:
        label = f"{trial['fold']} LR {trial['lr']:g}"
        for entry in trial['history']:
            epoch = f"{label}, epoch {entry['epoch']}"
            rows.append((epoch, {key: entry[key] for key in ('groups', 'samples', *CURVE_FIELDS)}))
            applied = [row for row in entry['history'] if row['step'] is not None]
            mean_times = {key: fmean(row[key] for row in applied) if applied else None for key in STEP_TIMES}
            timings.append((epoch, {'optimizer_steps': len(applied), **mean_times,
                                    'total_seconds': sum(mean_times.values()) if applied else None,
                                    'mean_update_batch_reward': fmean(row['reward'] for row in applied)
                                    if applied else None,
                                    'cache_clear_every_steps': trial['cache_clear_steps'], 'ooms': trial['cuda_ooms'],
                                    'peak_reserved_gib': trial['peak_reserved_gib']}))
            if pilot:
                for row in entry['history']:
                    tag = f"Step {row['step']}" if row['step'] is not None else 'Epoch tail'
                    updates.append((tag, {key: row[key] for key in ('groups', *CURVE_FIELDS, *STEP_TIMES)}))
    lines = ['### Training curves by epoch', '', *numeric_table(rows, 'Trial and epoch'), '',
             '### Mean timing per optimizer step', '', *numeric_table(timings, 'Trial and epoch'), '',
             'The epoch curves include all sampled groups. Mean step times use updates with four varied groups.', '']
    if updates:
        lines.extend(['### Pilot step curve', '', *numeric_table(updates, 'Update'), ''])
    return lines


def gate_reports(pilot):
    reports = {}
    for name in GATE_LABELS:
        path = TRAINING / f'{name}_equivalence.json'
        item = pilot['speedups'][name]
        gate = load_json(path)
        if (item['report_sha256'] != digest(path) or item['passed'] != gate['passed']
                or item['used'] and not item['passed']):
            raise ValueError(f'Pilot speedup flags differ from the saved {name} check')
        reports[name] = gate
    diagnostic = TRAINING / 'prefix_equivalence_diagnostic.json'
    if diagnostic.is_file():
        reports['prefix_diagnostic'] = load_json(diagnostic)
    return reports


def retrieved_table(cohort, panel):
    header = ' | '.join(METRICS)
    separator = '|---|' + '---:|' * len(METRICS)
    lines = [f"## {COHORTS[cohort]} ({panel['n']:,})", '', f'| System | {header} |', separator]
    for name, system in panel['systems'].items():
        mode, key = name.split('/')
        cells = ' | '.join(f"{system['metrics'][metric]:.4f}" for metric in METRICS)
        lines.append(f'| {SYSTEMS[key]}, {SETTINGS[mode]} | {cells} |')
    lines.extend(['', f'| Paired comparison (pp) | {header} |', separator])
    for pair in panel['paired95']:
        cells = ' | '.join(interval_cell(pair['metrics'][metric]) for metric in METRICS)
        lines.append(f"| GRPO vs {SYSTEMS[pair['baseline']]}, {SETTINGS[pair['mode']]} | {cells} |")
    lines.extend(['', '| System | Sub-queries | Fallback | Backfilled questions K10 / K6 | '
                  'Backfilled chunks K10 / K6 | Split (s/q) | Candidates (s/q) | Rerank (s/q) | '
                  'Selection (s/q) | Total (s/q) | Reranker pairs per question |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for name, system in panel['systems'].items():
        mode, key = name.split('/')
        seconds = ' | '.join(f"{system['seconds_per_question'][field]:.6f}"
                             for field in (*TIMES, 'seconds_with_split'))
        lines.append(f"| {SYSTEMS[key]}, {SETTINGS[mode]} | {system['mean_subqueries']:.2f} | "
                     f"{system['fallback_count'] / panel['n']:.2%} | {cutoff_cell(system['topup_counts'])} | "
                     f"{cutoff_cell(system['topup_chunks'])} | {seconds} | {system['pairs_per_question']:.2f} |")
    return [*lines, '']


def render(data):
    pilot = data['pilot']
    before, after = (pilot[key] for key in ('heldout_before', 'heldout_after'))
    prior = before['reward']
    result = after['reward']
    lines = ['# GRPO splitter experiment', '']
    if data.get('results'):
        pooled = data['results']['cv_eligible']['systems']
        headline = {name: pooled[f'C/{name}']['metrics']['complete@10'] for name in SYSTEMS}
        lines.extend([f"On the 2,251 pooled questions, GRPO reached **{headline['grpo']:.2%}** complete@10 "
                      f"with C and the DPO reranker. Rank-aware DPO reached **{headline['rankaware']:.2%}** "
                      f"and rules reached **{headline['rules']:.2%}**.", ''])
    elif not pilot['passed']:
        lines.extend(['The pilot gate stopped the experiment before full training and test evaluation.', ''])
    else:
        lines.extend(['The pilot passed.', ''])
    lines.extend(['## Speedups and equivalence', '', '| Speedup | Check | Used | Evidence |', '|---|---|---|---|'])
    for name, label in GATE_LABELS.items():
        record = pilot['speedups'][name]
        gate = data['equivalence'][name]
        outcome = 'Passed' if record['passed'] else 'Failed'
        used = 'Yes' if record['used'] else 'Plain path'
        reason = gate.get('reason', f"{gate.get('total_draws_matched', 0):,} archive draws matched exactly")
        link = f'../../split_training/grpo/{name}_equivalence.json'
        lines.append(f'| {label} | {outcome} | {used} | {heading_number(reason)}. [Check artifact]({link}) |')
    training = pilot['training']
    cadence = training['cache_clear_steps']
    lines.append(f"| CUDA allocator cleanup | Runtime check | Every {cadence} optimizer steps | "
                 f"{training['cuda_ooms']} recorded OOMs during pilot training. |")
    cached = data.get('archived_pairs', 0)
    lines.append('| Exact reranker score reuse | Text and chunk identity with matched adapter hash | '
                 + ('Yes' if data.get('results') else 'No reranker in pilot')
                 + f' | Reused {cached:,} lookups from existing checkpoints and calls. |')
    if 'prefix_diagnostic' in data['equivalence']:
        detail = data['equivalence']['prefix_diagnostic']
        lines.extend(['', f"The first prefix check stopped at the cache configuration check. The diagnostic "
                      f"then compared {detail['questions_compared']} real greedy splits and found "
                      f"{len(detail.get('differences', []))} changed texts. "
                      '[Prefix diagnostic](../../split_training/grpo/prefix_equivalence_diagnostic.json)'])
    gradient = data['equivalence']['gradient']
    if gradient.get('checkpointed_candidate_error'):
        measured = gradient.get('groups', [])
        lines.extend(['', 'With gradient checkpointing enabled, Qwen returned no prompt KV cache. '
                      f'The diagnostic with checkpointing disabled measured {len(measured)} of '
                      f'{len(gradient["qids"])} groups.'])
        if measured:
            lines.append(f"Maximum log-probability difference was {max(row['max_logp_abs_error'] for row in measured):.4f}. "
                         f"Maximum relative LoRA gradient error was "
                         f"{max(row['relative_lora_gradient_error'] for row in measured):.1%}.")
        if gradient.get('diagnostic_error'):
            lines.append('The 8 GB GPU ran out of memory during the diagnostic.')
    lines.extend(['', '## Pilot gate', '',
                  f"Fold 1 trained on {len(pilot['pool_qids']):,} questions for one epoch at LR 2e-5. The gate "
                  f'compared greedy system A reward on {before["question_count"]} held-out questions. Mean reward '
                  f'changed from **{prior:.4f}** to **{result:.4f}**, a change of **{result - prior:+.4f}**.', '',
                  *numeric_table([('Untrained', before), ('Pilot checkpoint', after)], 'Held-out splitter'), '',
                  *trial_curves([pilot['training']], pilot=True)])
    if data.get('selections'):
        lines.extend(['## Full training', '',
                      'Every update used four nonuniform groups of eight draws from the current adapter. '
                      'Advantages used the population standard deviation of the eight integer fact counts. '
                      'The token loss used a fixed denominator of 4,096, one update per rollout batch, '
                      'and no KL term. AdamW used a constant learning rate and zero weight decay.', '',
                      'The single-update loss used detached training-forward log probabilities for the '
                      'denominator, following the one-iteration GRPO convention. The importance ratio '
                      'was therefore one at the update. Generation used evaluation mode and the '
                      'training forward used the specified 0.05 LoRA dropout.', '',
                      *trial_curves(data['trials']), '## Held-out checkpoint selection', '',
                      'Each fold uses C and its own frozen Stage 1 DPO reranker. Selection maximizes held-out '
                      'complete@10. Ties favor the earlier epoch and then the smaller learning rate.', '',
                      '| Fold | LR | Epoch | Complete@10 | Selected | Adapter |',
                      '|---|---:|---:|---:|---|---|'])
        for fold, selection in data['selections'].items():
            for trial in selection['trials']:
                marked = 'Yes' if trial == selection['selected'] else ''
                path = f'../../split_training/grpo/{trial["path"]}'
                lines.append(f'| {fold} | {trial["lr"]:g} | {trial["epoch"]} | {trial["complete@10"]:.4f} | '
                             f'{marked} | [Checkpoint]({path}) |')
        lines.extend(['', '## Test protocol', '',
                      'Saved A and C rankings reproduced all seven baseline metrics for every question. The GRPO '
                      'splitter and reranker each used held-out selection within their own outer fold. Evaluation '
                      'uses the existing rule fallback for outputs without parsed sub-queries. Training instead '
                      'assigns zero reward to such outputs. Every context has exactly K unique chunks, at most two '
                      'per article, and K=6 as the prefix of K=10. Candidates, ordering, top-up and fact matching '
                      'follow the saved rank-aware experiment. Hits, MAP and MRR use upstream evaluator commit '
                      '`3dd4d4e`. [Reference rankings](../rankaware/RANKAWARE_REPORT.md)', '',
                      f'The two test cohorts and the descriptive no-positive cohort use {BOOTSTRAPS:,} paired '
                      f'bootstrap resamples within outer folds, with seed {BOOTSTRAP_SEED}. Intervals describe '
                      'question-level variation for these fitted models. Cached reranker scores retain their '
                      'recorded pair latencies. Latency includes the saved splitter time and amortized '
                      'candidate and reranker work. [Frozen 501-question stratum](../rankaware/STEP0_OVERLAP.md)', ''])
        for cohort in ('cv_eligible', 'seed13_test', 'no_overlap'):
            lines.extend(retrieved_table(cohort, data['results'][cohort]))
    lines.extend(['## Recorded GPU workload', '', '| Stage | GPU hours |', '|---|---:|'])
    for name, seconds in data['gpu_seconds'].items():
        lines.append(f"| {name.replace('_', ' ')} | {seconds / 3600:.4f} |")
    lines.extend([f"| Total | {sum(data['gpu_seconds'].values()) / 3600:.4f} |", '',
                  'GPU hours report elapsed time for completed GPU workloads, including their host-side operations. '
                  'Interrupted attempts may be absent.', '',
                  '[Pilot data and step history](../../split_training/grpo/pilot.json) · '
                  '[Machine-readable results](grpo_metrics.json)', ''])
    if data.get('results'):
        lines.extend(['[Test rankings](rankings) · [Candidate lists](candidates.json)', ''])
    if data.get('resume_audits'):
        lines.extend(['## Training interruptions', '', 'Later trials saved recovery snapshots at completed updates. '
                      'The timing table includes the discarded work recorded in the logs.', '',
                      '| Fold | LR | Epoch | Restored question cursor | Restored optimizer step | '
                      'Last logged question cursor | Discarded logged updates | Record |',
                      '|---|---:|---:|---:|---:|---:|---:|---|'])
        for record in data['resume_audits']:
            lines.append(f"| {record['fold']} | {record['learning_rate']:g} | {record['interrupted_epoch']} | "
                         f"{record.get('question_cursor_at_resume', 0)} | {record['completed_optimizer_step_at_resume']} | "
                         f"{record['questions_processed_before_interruption']} | "
                         f"{record['discarded_logged_optimizer_steps']} | "
                         f"[Details](../../split_training/grpo/{record['artifact']}) |")
        lines.append('')
    return '\n'.join(lines)


def write_report(data, *, pilot_only=False):
    if any(not math.isfinite(seconds) or seconds < 0 for seconds in data['gpu_seconds'].values()):
        raise ValueError('Invalid GPU timing in the GRPO stage summaries')
    summary = OUT / ('grpo_pilot_metrics.json' if pilot_only else 'grpo_metrics.json')
    report = OUT / 'GRPO_PILOT_REPORT.md' if pilot_only else REPORT
    if summary.exists() and load_json(summary) != data:
        raise ValueError(f'Existing GRPO metrics differ at {summary}')
    content = render(data)
    if report.exists() and report.read_text(encoding='utf-8') != content:
        raise ValueError(f'Existing GRPO report differs at {report}')
    if not summary.exists():
        write_json(summary, data)
    if not report.exists():
        temporary = report.with_suffix('.md.tmp')
        temporary.write_text(content, encoding='utf-8')
        temporary.rename(report)
    print(f'Saved {report}', flush=True)


def pilot_workload(pilot, equivalence):
    result = {}
    for name, gate in equivalence.items():
        result[f'{name}_equivalence'] = gate.get('gpu_job_wall_seconds', gate.get('gpu_seconds', 0.0))
    result['pilot_training'] = pilot['training']['gpu_seconds']
    for name in ('heldout_before', 'heldout_after'):
        result[f'pilot_{name}'] = pilot[name]['seconds']
    return result


def run_evaluation(batch_size):
    pilot = pilot_inputs()
    if not pilot['passed']:
        raise ValueError('The pilot gate did not pass. The evaluation must stop before opening new test outputs.')
    equivalence = gate_reports(pilot)
    state = reference_inputs()
    old, queries, chunks, folds, frozen, cohorts, checkpoints, calculate = state
    ranked, subqueries = archived_baselines(state)
    selections = selection_records(folds, frozen['folds_sha256'])
    outputs, proofs = test_outputs(folds, selections)
    bundles, timing = test_bundles(cohorts['cv_eligible'], outputs, {'stage0': frozen, 'test_sources': proofs},
                                  old, chunks)
    fresh, runtime = new_rankings(bundles, folds, queries, chunks, checkpoints, calculate, batch_size)
    ranked.update(fresh)
    subqueries['grpo'] = {qid: len(bundle['lists']) - 1 for qid, bundle in bundles.items()}
    panels, question_scores = summarize(ranked, subqueries, cohorts, folds)
    trials = [load_json(TRAINING / fold / f'lr_{lr:g}' / 'trial.json') for fold in FOLDS for lr in LRS]
    heldout = [trial for selection in selections.values() for trial in selection['trials']]
    test = [load_json(TRAINING / fold / 'test_provenance.json') for fold in FOLDS]
    costs = [row['runtime'] for row in heldout if 'runtime' in row] + list(runtime.values())
    archive_hits = sum(row['archived_pairs'] + row['staged_pairs'] for row in costs)
    seconds = {**pilot_workload(pilot, equivalence), 'full_training': sum(trial['gpu_seconds'] for trial in trials),
               'heldout_generation': sum(row.get('generation_batch_seconds', 0) for row in heldout),
               'heldout_candidates': sum(row.get('candidate_gpu_seconds', 0) for row in heldout),
               'heldout_reranking': sum(row.get('runtime', {}).get('gpu_job_wall_seconds', 0) for row in heldout),
               'test_generation': sum(row['generation_batch_seconds'] for row in test),
               'test_candidates': timing['gpu_seconds'],
               'test_reranking': sum(row['gpu_job_wall_seconds'] for row in runtime.values())}
    resumes = [{**load_json(path), 'artifact': path.name} for path in sorted(TRAINING.glob('resume_audit*.json'))]
    if resumes:
        seconds['discarded_training_logged'] = sum(record[f'discarded_logged_{part}_seconds']
                                                    for record in resumes
                                                    for part in ('generation', 'reward', 'update'))
    write_report({'pilot': pilot, 'equivalence': equivalence, 'trials': trials, 'selections': selections,
                  'results': panels, 'archived_pairs': archive_hits,
                  'question_ids': cohorts['cv_eligible'], 'cohort_ids': cohorts, 'metrics': list(METRICS),
                  'question_scores': question_scores, 'candidate_runtime': timing, 'ranking_runtime': runtime,
                  'test_sources': proofs, 'gpu_seconds': seconds, 'resume_audits': resumes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--assert-baselines', action='store_true')
    action.add_argument('--report-pilot', action='store_true')
    parser.add_argument('--batch-size', type=int, default=192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.assert_baselines:
        archived_baselines(reference_inputs())
    elif args.report_pilot:
        pilot = pilot_inputs()
        equivalence = gate_reports(pilot)
        write_report({'pilot': pilot, 'equivalence': equivalence, 'gpu_seconds': pilot_workload(pilot, equivalence)},
                     pilot_only=pilot['passed'])
    else:
        run_evaluation(args.batch_size)


if __name__ == '__main__':
    main()
