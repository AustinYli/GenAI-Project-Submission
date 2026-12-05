"""Evaluate the frozen rank-aware splitter alongside the staged reference rankings."""

import argparse
from collections import Counter
import json
import math
from os.path import relpath
from pathlib import Path
import re
import runpy
from statistics import fmean
import sys
from time import perf_counter

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
STAGED = OUT.parent / 'staged'
TRAINING = ROOT / 'outputs' / 'split_training' / 'rankaware'
sys.path[:0] = [str(STAGED), str(TRAINING), str(ROOT)]

from common.data import load_json
from evaluate import CUTS, FOLDS, Unit, bundle_pairs, digest, evaluate_rows, matched_inputs, selected_checkpoints
from hybrid_claims.llm_compare import valid_lines
from hybrid_claims.llm_generate import DESIGN, write_json
from hybrid_claims.reranker_dpo_c_report import BOOTSTRAPS, BOOTSTRAP_SEED, METRICS
from hybrid_claims.reranker_step1 import MAX_LENGTH, MODEL, REVISION
from hybrid_claims.reranker_step1_report import SPLIT_NAMES, UPSTREAM, evaluation_sets
from hybrid_claims.split_training_cv_metrics import raw_greedy
from stage0_builder import CV
from stage_reports import (
    TIMES, comparison_key, condition, cutoff_cell, describe, expected_units, interval_cell, paired,
    require_report, score_row, stratum_indexes, verify_unit,
)
from stage1_select import save_markdown_once


SYSTEMS = {
    'rules': 'Rules',
    'few_dpo': 'Old few-shot DPO',
    'new_few_dpo': 'NEW few-shot DPO',
    'new_zero_dpo': 'NEW zero-shot DPO',
    'union': 'UNION of rules and NEW few-shot DPO',
}
SETTINGS = (('none', 'A', 3), ('base', 'C', 2), ('dpo', 'C', 4))
SETTING_LABELS = {'none': 'A, no reranker', 'base': 'C, base reranker', 'dpo': 'C, DPO reranker'}
PROMPTS = {'new_few_dpo': ('few', 'nf4'), 'new_zero_dpo': ('zero', 'bf16')}
STEP0 = OUT / 'STEP0_OVERLAP.md'
STEP1 = TRAINING / 'STEP1_PAIRS.md'
STEP1_SUMMARY = TRAINING / 'pair_build.json'
STEP2 = TRAINING / 'STEP2_TRAINING.md'
STEP2_SUMMARY = TRAINING / 'step2_summary.json'
CANDIDATES = OUT / 'rankaware_candidates.json'
RANKINGS = OUT / 'rankaware_rankings'


def require_step2():
    gates = (STEP0, STEP1, STEP1_SUMMARY, STEP2, STEP2_SUMMARY)
    for path in gates:
        if not path.is_file() or not path.read_text(encoding='utf-8').strip():
            raise FileNotFoundError(f'Finish the preceding step before opening its test data: {path}')
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in gates}


def frozen_generations(folds):
    full = {name: {} for name in PROMPTS}
    hashes = {}
    folds_sha256 = digest(CV / 'folds.json')
    for fold in FOLDS:
        for name, (prompt, precision) in PROMPTS.items():
            directory = TRAINING / fold / f'3b_{prompt}'
            pairs_path = directory / 'pairs.json'
            selection_path = directory / 'selection.json'
            raw_path = directory / 'test_trained.json'
            proof_path = directory / 'test_provenance.json'
            proof = load_json(proof_path)
            selection = load_json(selection_path)
            selected = selection['selected']
            qids = folds[fold]['test']
            pair_rows = load_json(pairs_path)['pairs']
            train_ids = {row['qid'] for row in pair_rows}
            if (len(train_ids) != len(pair_rows) or not train_ids <= set(folds[fold]['train'])
                    or train_ids & set(qids) or selection['question_ids'] != folds[fold]['heldout']
                    or set(selection['question_ids']) & set(qids)
                    or selection['fold'] != fold or selection['prompt'] != prompt
                    or selection['pairs_sha256'] != digest(pairs_path)
                    or selection['folds_sha256'] != folds_sha256
                    or selected != max(selection['trials'], key=lambda t: (t['complete@10'], -t['epoch'], -t['lr']))):
                raise ValueError(f'Training or selection did not match its frozen fold and rule in {directory}')
            checkpoint = Path(selected['path']).resolve()
            if (not checkpoint.is_relative_to(directory.resolve())
                    or proof['fold'] != fold or proof['prompt'] != prompt
                    or proof['folds_sha256'] != folds_sha256 or proof['question_count'] != len(qids)
                    or proof['selection_sha256'] != digest(selection_path)
                    or proof['raw_sha256'] != digest(raw_path)
                    or proof['adapter_sha256'] != selected['adapter_sha256']
                    or (proof['epoch'], proof['lr']) != (selected['epoch'], selected['lr'])
                    or selected['precision'] != precision):
                raise ValueError(f'Test generation provenance did not match its held-out selection in {directory}')
            for filename, signature in selected['adapter_sha256'].items():
                if Path(filename).name != filename or digest(checkpoint / filename) != signature:
                    raise ValueError(f'Test generation checkpoint changed at {checkpoint}')
            raw = raw_greedy(raw_path, qids, f'3b_{prompt}', precision, checkpoint)
            rows = load_json(raw_path)['rows']
            for qid, text in raw.items():
                seconds = rows[str(qid)]['seconds']
                if qid in full[name] or not math.isfinite(seconds) or seconds < 0:
                    raise ValueError(f'Duplicate question or invalid generation timing in {raw_path}, qid {qid}')
                full[name][qid] = (text, seconds)
            for path in (pairs_path, selection_path, raw_path, proof_path):
                hashes[path.relative_to(ROOT).as_posix()] = digest(path)
    return full, hashes


def stage_name(unit):
    return condition(unit.reranker, unit.system, unit.mode, 'topup')


def setting_label(key):
    reranker, system, _, _ = key.split('/')
    return f'{SYSTEMS[system]}, {SETTING_LABELS[reranker]}'


def plan_units():
    references, new = [], []
    for reranker, mode, stage in SETTINGS:
        for fold in FOLDS if reranker == 'dpo' else (None,):
            references.extend((stage, Unit(name, mode, reranker, fold)) for name in ('rules', 'few_dpo'))
            new.extend(Unit(name, mode, reranker, fold) for name in PROMPTS)
            if reranker == 'dpo':
                new.append(Unit('union', mode, reranker, fold))
    return references, new


def union_texts(rule_texts, new_texts):
    return list(dict.fromkeys([*rule_texts, *new_texts]))


def prepare_candidates(qids, old, generations):
    from rankaware_retrieval import matched_lists

    started = perf_counter()
    with matched_lists() as builder:
        retriever = builder.retrieval
        start = perf_counter()
        retriever.prepare(qids)
        whole_seconds = (perf_counter() - start) / len(qids)
        parsed = {}
        for qid in qids:
            rule = old[qid]['rules']
            rule_texts = rule['texts'][1:]
            if (retriever.whole[qid] != rule['lists'][0]
                    or retriever.backfill.get(qid, []) != rule['backfill']
                    or retriever._rule_claims(qid) != rule_texts):
                raise ValueError(f'The rank-aware retriever differs from the staged whole list or rules for {qid}')
            entries = {}
            for name in PROMPTS:
                raw, split_seconds = generations[name][qid]
                start = perf_counter()
                lines = valid_lines(raw)
                texts = lines or rule_texts
                entries[name] = (texts, not lines, split_seconds, perf_counter() - start)
            few, fallback, elapsed, cpu = entries['new_few_dpo']
            start = perf_counter()
            combined = union_texts(rule_texts, few)
            entries['union'] = (combined, fallback, elapsed, cpu + perf_counter() - start)
            parsed[qid] = entries
        texts = list(dict.fromkeys(text for row in parsed.values() for item in row.values() for text in item[0]))
        start = perf_counter()
        ranks = retriever._claim_lists(texts, hybrid=True)
        claim_seconds = (perf_counter() - start) / max(1, len(texts))
        rows = []
        for qid in qids:
            rule = old[qid]['rules']
            if any(ranks[text] != ids for text, ids in zip(rule['texts'][1:], rule['lists'][1:], strict=True)):
                raise ValueError(f'The rank-aware retriever changed an archived rule list for {qid}')
            systems = {name: {'qid': qid, 'texts': [rule['texts'][0], *texts],
                              'lists': [rule['lists'][0], *(ranks[text] for text in texts)],
                              'backfill': rule['backfill'], 'fallback': fallback, 'split_seconds': split_seconds,
                              'candidate_seconds': whole_seconds + cpu + claim_seconds * len(set(texts))}
                       for name, (texts, fallback, split_seconds, cpu) in parsed[qid].items()}
            rows.append({'qid': qid, 'systems': systems})
        gpu_seconds = retriever.gpu_seconds
    return rows, {'gpu_seconds': gpu_seconds, 'wall_seconds': perf_counter() - started,
                  'distinct_subqueries': len(texts)}


def candidates(qids, old, generations, fingerprints, chunks):
    if CANDIDATES.is_file():
        saved = load_json(CANDIDATES)
        if saved['design'] != fingerprints:
            raise ValueError(f'Existing {CANDIDATES.name} does not match the frozen inputs')
        rows, runtime = saved['rows'], saved['runtime']
    else:
        rows, runtime = prepare_candidates(qids, old, generations)
        write_json(CANDIDATES, {'design': fingerprints, 'runtime': runtime, 'rows': rows})
    if [row['qid'] for row in rows] != qids:
        raise ValueError('Rank-aware candidates have an incorrect question cohort')
    for row in rows:
        qid, bundles = row['qid'], row['systems']
        rule = old[qid]['rules']
        if set(bundles) != {*PROMPTS, 'union'}:
            raise ValueError(f'Unexpected rank-aware systems for question {qid}')
        expected = {}
        for name in PROMPTS:
            raw, seconds = generations[name][qid]
            lines = valid_lines(raw)
            expected[name] = (lines or rule['texts'][1:], not lines, seconds)
        few, fallback, seconds = expected['new_few_dpo']
        expected['union'] = (union_texts(rule['texts'][1:], few), fallback, seconds)
        for name, bundle in bundles.items():
            texts, fallback, seconds = expected[name]
            lists = bundle['lists']
            if (bundle['qid'] != qid or bundle['texts'] != [rule['texts'][0], *texts]
                    or bundle['split_seconds'] != seconds or bundle['fallback'] is not fallback
                    or len(lists) != len(bundle['texts']) or lists[0] != rule['lists'][0]
                    or bundle['backfill'] != rule['backfill']
                    or any(len(ids) != DESIGN['extra_depth'] or len(ids) != len(set(ids))
                           or any(type(cid) is not int or not 0 <= cid < len(chunks) for cid in ids)
                           for ids in lists[1:])):
                raise ValueError(f'Invalid candidate pool for question {qid}, {name}')
            if name != 'union' and fallback and lists != rule['lists']:
                raise ValueError(f'Fallback differs from the archived rule lists for question {qid}, {name}')
    return {row['qid']: row['systems'] for row in rows}, runtime


def unit_question_ids(unit, qids, folds):
    return folds[unit.fold]['test'] if unit.fold else qids


def archived_unit(stage, unit, qids, folds, frozen, checkpoints):
    path = STAGED / f'stage{stage}_rankings' / unit.filename
    saved = load_json(path)
    previous = require_report(stage - 1, STAGED)
    provenance = {'preceding_report': {'name': previous.name, 'sha256': digest(previous)},
                  **frozen, 'cap': DESIGN['cap'], 'cutoffs': list(CUTS)}
    verify_unit(saved, path, stage, qids, folds, expected_units(stage), provenance)
    if unit.fold:
        checkpoint = checkpoints[unit.fold, 'dpo']['metadata']
        fields = ('adapter', 'adapter_sha256', 'selection_sha256')
        if any(saved['design'][field] != checkpoint[field] for field in fields):
            raise ValueError(f'Archived rankings used a different checkpoint in {path}')
    return saved['rows'], {'sha256': digest(path), 'archived': True}


def score_new_unit(unit, qids, folds, all_bundles, queries, chunks, checkpoints, fingerprints, batch_size):
    unit_qids = unit_question_ids(unit, qids, folds)
    checkpoint = checkpoints[unit.fold, 'dpo'] if unit.fold else {'path': None, 'metadata': {}}
    scorer = {'name': MODEL, 'revision': REVISION, 'dtype': 'float16', 'max_length': MAX_LENGTH}
    design = {'schema': 1, 'system': unit.system, 'mode': unit.mode, 'reranker': unit.reranker,
              'fold': unit.fold, 'question_ids': unit_qids, 'cap': DESIGN['cap'], 'cutoffs': list(CUTS),
              'scoring_model': scorer if unit.mode == 'C' else None, **checkpoint['metadata'], **fingerprints}
    path = RANKINGS / unit.filename
    bundles = [all_bundles[qid][unit.system] for qid in unit_qids]
    pairs = dict.fromkeys(pair for bundle in bundles for pair in bundle_pairs(bundle, unit.mode))
    if path.is_file():
        saved = load_json(path)
        if saved['design'] != design or [row['qid'] for row in saved['rows']] != unit_qids:
            raise ValueError(f'Existing ranking does not match its frozen inputs at {path}')
        print(f'Keeping completed {path.name}', flush=True)
        rows, runtime = saved['rows'], saved['runtime']
    else:
        print(f'Ranking {unit.system}, {SETTING_LABELS[unit.reranker]}, {unit.fold or "all folds"}', flush=True)
        if pairs:
            from rankaware_logits import score_pairs

            scores, runtime = score_pairs(pairs, chunks, checkpoint=checkpoint['path'], batch_size=batch_size)
            if scores.keys() != pairs.keys():
                raise ValueError('Reranking scored a different set of text–chunk pairs')
        else:
            scores = {}
            runtime = {'requested_pairs': 0, 'archived_pairs': 0, 'staged_pairs': 0, 'new_pairs': 0,
                       'gpu_job_wall_seconds': 0.0, 'new_scoring_wall_seconds': 0.0, 'cache': None}
        rows = evaluate_rows(bundles, queries, chunks, unit.mode, ['topup'], scores)
        if path.exists():
            raise FileExistsError(f'Another process already saved {path}')
        write_json(path, {'design': design, 'runtime': runtime, 'rows': rows})
    timings = (runtime['gpu_job_wall_seconds'], runtime['new_scoring_wall_seconds'])
    counts = [runtime[key] for key in ('archived_pairs', 'staged_pairs', 'new_pairs')]
    if (runtime['requested_pairs'] != len(pairs) or sum(counts) != len(pairs)
            or any(type(count) is not int or count < 0 for count in counts)
            or any(not math.isfinite(value) or value < 0 for value in timings)):
        raise ValueError(f'Invalid scoring runtime in {path}')
    return rows, {'sha256': digest(path), 'archived': False, **runtime}


def record_scores(unit, rows, scored, chunks, queries, calculate_metrics):
    name = stage_name(unit)
    records = scored.setdefault(name, {})
    for row in rows:
        qid = row['qid']
        if qid in records:
            raise ValueError(f'Multiple rankings for question {qid}, {name}')
        records[qid] = score_row(row, 'topup', name, chunks, queries[qid], calculate_metrics)


def comparison_pairs():
    pairs = []
    for reranker, mode, _ in SETTINGS:
        def key(name):
            return condition(reranker, name, mode)

        pairs.extend((key(left), key(right)) for left, right in (
            ('new_few_dpo', 'few_dpo'), ('new_zero_dpo', 'few_dpo'), ('new_few_dpo', 'rules'),
        ))
    pairs.extend((condition('dpo', 'union', 'C'), condition('dpo', right, 'C'))
                 for right in ('rules', 'new_few_dpo'))
    return pairs


def describe_extended(records):
    result = describe(records)
    for key in (*TIMES, 'seconds_with_split'):
        samples = [row['times'][key] for row in records]
        p50, p95 = np.quantile(samples, (0.5, 0.95))
        result.setdefault('latency_quantiles', {})[key] = {'p50': float(p50), 'p95': float(p95)}
    return result


def summarize(scored, cohorts, qids, folds, old, new):
    order = [condition(reranker, name, mode) for reranker, mode, _ in SETTINGS for name in SYSTEMS
             if name != 'union' or reranker == 'dpo']
    if set(scored) != set(order) or any(sorted(records) != qids for records in scored.values()):
        raise ValueError('Evaluation rankings did not cover the entire cohort under every requested setting')
    arrays = {name: np.array([records[qid]['metrics'] for qid in qids]) for name, records in scored.items()}
    panels = {}
    for cohort, subset in cohorts.items():
        panel = stratum_indexes(qids, subset, folds)
        counts = {}
        for name in SYSTEMS:
            source = old if name in ('rules', 'few_dpo') else new
            counts_i = [len(source[qid][name]['texts']) - 1 for qid in subset]
            counts[name] = {'n': len(counts_i), 'mean': fmean(counts_i),
                            'histogram': dict(sorted(Counter(counts_i).items()))}
        panels[cohort] = {'n': len(subset), 'fold_counts': {name: len(index) for name, index in panel.items()},
                          'systems': {name: describe_extended([scored[name][qid] for qid in subset]) for name in order},
                          'paired95': {comparison_key(left, right): {'left': left, 'right': right,
                                       'metrics': paired(arrays[left], arrays[right], panel)}
                                       for left, right in comparison_pairs()}, 'subqueries': counts}
    return panels, {name: values.tolist() for name, values in arrays.items()}


def earlier_report(path):
    def rebase(match):
        destination = match[1]
        if destination.startswith('#') or '://' in destination:
            return match[0]
        local, marker, anchor = destination.partition('#')
        relative = Path(relpath(path.parent / local, OUT)).as_posix()
        return f']({relative}{marker}{anchor})'

    return [re.sub(r'\]\(([^)]+)\)', rebase, '#' + line if line.startswith('#') else line)
            for line in path.read_text(encoding='utf-8').strip().splitlines()]


def highlights(results):
    lines = ['## Complete@10 results in the matched C setting', '',
             '| Cohort | Reranker | NEW few-shot vs old few-shot | NEW few-shot vs rules | UNION vs rules |',
             '|---|---|---:|---:|---:|']
    for cohort in ('cv_eligible', 'seed13_test'):
        panel = results[cohort]['paired95']
        for mode in ('base', 'dpo'):
            def cell(left, right):
                item = panel[comparison_key(condition(mode, left, 'C'), condition(mode, right, 'C'))]
                return interval_cell(item['metrics']['complete@10'])

            old, rules = (cell('new_few_dpo', ref) for ref in ('few_dpo', 'rules'))
            union = cell('union', 'rules') if mode == 'dpo' else '—'
            lines.append(f'| {SPLIT_NAMES[cohort]} | {SETTING_LABELS[mode]} | {old} | {rules} | {union} |')
    return lines


def render(data):
    hours = data['gpu_hours']
    lines = ['# Rank-aware splitter evaluation', '',
             'The pooled cohort contains 2,251 out-of-fold questions. The 1,574 fixed test questions form a subset '
             'of those predictions. Each fitted splitter and reranker was selected on its own fold’s held-out '
             'questions. The recorded splitter preferences and selection IDs are disjoint from their outer test '
             'questions. Every context has K unique chunks and at most two chunks per article. K=6 is the prefix '
             'of K=10. Original whole-question backfill supplies any shortfall after selection.', '',
             'A takes turns among the unreordered hybrid lists. C reranks each list against its own text before '
             'taking turns. UNION uses rule sub-queries in order, then NEW few-shot sub-queries in order. The first '
             'occurrence of each identical sub-query remains. The whole question stays first. The rule split and '
             'old few-shot DPO use the saved staged rankings in every setting.', '',
             'Complete@K requires all gold facts. Hits, MAP and MRR use the upstream evaluator at commit `3dd4d4e`. '
             'Paired estimates and 95% percentile intervals are in percentage points. Each comparison resamples '
             f'{BOOTSTRAPS:,} times within the outer folds, using the same questions for both conditions and '
             f'seed {BOOTSTRAP_SEED}.', '',
             'Latency combines saved generation time, amortized candidate preparation, amortized scoring time '
             'and selection. Cached scores keep the recorded latency of the original scoring call. Candidate '
             'preparation uses its measured cached workload, with one share of whole-question preparation and '
             'one share per distinct sub-query. These component estimates differ from total experiment wall time.', '',
             f"Recorded GPU work used **{sum(hours.values()):.3f} hours** across pair construction "
             f"({hours['pair_construction']:.3f}), training and generation ({hours['training_generation']:.3f}), "
             f"candidate building ({hours['evaluation_candidates']:.3f}), and new reranker scoring plus loading "
             f"({hours['evaluation_reranker']:.3f}). Completed calls may omit work from interrupted runs. "
             f"The evaluation scored {sum(item.get('new_pairs', 0) for item in data['runtime'].values()):,} new pairs.", '',
             '[Overlap](STEP0_OVERLAP.md) · '
             '[Preference pairs](../../split_training/rankaware/STEP1_PAIRS.md) · '
             '[Training, selection and fold checks](../../split_training/rankaware/STEP2_TRAINING.md) · '
             '[Machine-readable results](rankaware_metrics.json) · [Rankings](rankaware_rankings)', '']
    lines.extend([*highlights(data['results']), ''])
    header = ' | '.join(METRICS)
    separator = '|---|' + '---:|' * len(METRICS)
    for cohort in ('cv_eligible', 'seed13_test'):
        panel = data['results'][cohort]
        lines.extend([f"## {SPLIT_NAMES[cohort]} ({panel['n']:,})", '',
                      f'| System | {header} |', separator])
        for name, info in panel['systems'].items():
            metrics = ' | '.join(f"{info['metrics'][metric]:.4f}" for metric in METRICS)
            lines.append(f'| {setting_label(name)} | {metrics} |')
        lines.extend(['', f'| Paired comparison | {header} |', separator])
        for item in panel['paired95'].values():
            cells = ' | '.join(interval_cell(item['metrics'][metric]) for metric in METRICS)
            lines.append(f"| {setting_label(item['left'])} vs {setting_label(item['right'])} | {cells} |")
        lines.extend(['', '| System | Topped-up questions K10 / K6 | Topped-up chunks K10 / K6 | Fallback | '
                      'Split (s/q) | Candidates (s/q) | Rerank (s/q) | Selection (s/q) | Mean total (s/q) | '
                      'P50 total (s/q) | P95 total (s/q) | Pairs per question |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for name, info in panel['systems'].items():
            counts = ' | '.join(cutoff_cell(info[key]) for key in ('topup_counts', 'topup_chunks'))
            seconds = ' | '.join(f"{info['seconds_per_question'][key]:.6f}" for key in (*TIMES, 'seconds_with_split'))
            total = info['latency_quantiles']['seconds_with_split']
            lines.append(f"| {setting_label(name)} | {counts} | {info['fallback_count']:,} | {seconds} | "
                         f"{total['p50']:.6f} | {total['p95']:.6f} | {info['pairs_per_question']:.2f} |")
        histograms = {name: {int(k): v for k, v in item['histogram'].items()}
                      for name, item in panel['subqueries'].items()}
        bins = sorted(set().union(*histograms.values()))
        bins_header = ' | '.join(str(k) for k in bins)
        lines.extend(['', '### Sub-query count distribution', '', f'| Splitter | Mean | {bins_header} |',
                      '|---|---:|' + '---:|' * len(bins)])
        for name, item in panel['subqueries'].items():
            counts = ' | '.join(f'{histograms[name].get(k, 0):,}' for k in bins)
            lines.append(f"| {SYSTEMS[name]} | {item['mean']:.2f} | {counts} |")
        lines.append('')
    for path in (STEP0, STEP1, STEP2):
        lines.extend([*earlier_report(path), ''])
    return '\n'.join(lines)


def evaluate(batch_size):
    gates = require_step2()
    old, queries, chunks, folds, frozen = matched_inputs()
    cohorts = evaluation_sets(queries, load_json(CV / 'folds.json'))
    qids = cohorts['cv_eligible']
    full, generation_hashes = frozen_generations(folds)
    if any(sorted(arm) != qids for arm in full.values()):
        raise ValueError('Rank-aware predictions do not cover exactly the pooled CV cohort')
    inputs = {'stage0': frozen, 'gates': gates, 'generations': generation_hashes}
    new, candidate_runtime = candidates(qids, old, full, inputs, chunks)
    checkpoints = selected_checkpoints(folds)
    calculate_metrics = runpy.run_path(str(UPSTREAM))['calculate_metrics']
    reference_units, new_units = plan_units()
    scored, runtime = {}, {}
    for stage, unit in reference_units:
        rows, runtime[unit.filename] = archived_unit(stage, unit, qids, folds, frozen, checkpoints)
        record_scores(unit, rows, scored, chunks, queries, calculate_metrics)
    fingerprints = {'candidate_sha256': digest(CANDIDATES), 'folds_sha256': frozen['folds_sha256']}
    for unit in new_units:
        rows, runtime[unit.filename] = score_new_unit(unit, qids, folds, new, queries, chunks,
                                                       checkpoints, fingerprints, batch_size)
        record_scores(unit, rows, scored, chunks, queries, calculate_metrics)
    results, question_scores = summarize(scored, cohorts, qids, folds, old, new)
    gpu_seconds = {'pair_construction': load_json(STEP1_SUMMARY)['gpu_seconds'],
                   'training_generation': load_json(STEP2_SUMMARY)['gpu_seconds'],
                   'evaluation_candidates': candidate_runtime['gpu_seconds'],
                   'evaluation_reranker': sum(item.get('gpu_job_wall_seconds', 0) for item in runtime.values())}
    if any(not math.isfinite(value) or value < 0 for value in gpu_seconds.values()):
        raise ValueError('Invalid GPU timing in step summaries')
    data = {'question_ids': qids, 'metrics': list(METRICS), 'upstream_evaluator_commit': '3dd4d4e',
            'bootstrap': {'draws': BOOTSTRAPS, 'seed': BOOTSTRAP_SEED, 'strata': 'outer CV fold'},
            'provenance': inputs, 'candidate_runtime': candidate_runtime, 'runtime': runtime,
            'gpu_hours': {key: value / 3600 for key, value in gpu_seconds.items()},
            'results': results, 'question_scores': question_scores}
    metrics_path = OUT / 'rankaware_metrics.json'
    if metrics_path.is_file():
        if load_json(metrics_path) != json.loads(json.dumps(data)):
            raise ValueError(f'Existing metrics do not match the frozen evaluation at {metrics_path}')
    else:
        write_json(metrics_path, data)
    path = OUT / 'RANKAWARE_REPORT.md'
    save_markdown_once(path, render(data))
    print(f'Saved {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    evaluate(args.batch_size)


if __name__ == '__main__':
    main()
