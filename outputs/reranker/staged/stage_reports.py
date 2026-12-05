"""Score completed staged rankings and write the gated CPU reports."""

import argparse
from hashlib import file_digest
import math
import runpy
from statistics import fmean

import numpy as np

from evaluate import plan_stage
from stage0_builder import CV, OUT, SYSTEMS
from common.data import gold_facts, load_chunks, load_json, load_queries
from common.metrics import facts_found
from hybrid_claims.llm_generate import write_json
from hybrid_claims.reranker_dpo_c_report import BOOTSTRAP_SEED, BOOTSTRAPS, METRICS, paired_intervals
from hybrid_claims.reranker_step1_report import SPLIT_NAMES, UPSTREAM, evaluation_sets, validated_texts


FOLDS = ('fold_1', 'fold_2')
BUDGETS = ('topup', 'no_topup')
SYSTEM_LABELS = {'rules': 'Rules', 'zero_base': 'Zero-shot untrained', 'zero_dpo': 'Zero-shot DPO',
                 'few_base': 'Few-shot untrained', 'few_dpo': 'Few-shot DPO'}
RERANKER_LABELS = {'none': 'No reranker', 'base': 'Base reranker', 'dpo': 'DPO reranker',
                   'bt': 'Bradley–Terry reranker', 'legacy': 'Earlier lexical lists'}
BUDGET_LABELS = {'topup': 'Top-up', 'no_topup': 'No top-up'}
TITLES = {2: 'Matched lists with the base reranker', 3: 'Matched lists without a reranker',
          4: 'Matched lists with trained rerankers'}
TIMES = ('split_seconds', 'candidate_seconds', 'reranker_seconds', 'selection_seconds')
DECISION_METRICS = ('complete@10', 'Hits@4', 'MRR@10')


def condition(reranker, system, mode, budget='topup'):
    return '/'.join((reranker, system, mode, budget))


def label(key):
    reranker, system, mode, budget = key.split('/')
    return f'{SYSTEM_LABELS[system]}, {mode}, {RERANKER_LABELS[reranker]}, {BUDGET_LABELS[budget]}'


def sha(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def report_path(stage, out=OUT):
    return out / ('STAGED_REPORT.md' if stage == 5 else f'STAGE{stage}_REPORT.md')


def metrics_path(stage, out=OUT):
    return out / f'stage{stage}_metrics.json'


def require_report(stage, out=OUT):
    path = report_path(stage, out)
    text = path.read_text(encoding='utf-8').strip() if path.is_file() else ''
    heading, _, body = text.partition('\n')
    if not heading.startswith(f'# Stage {stage} ') or not body.strip():
        raise FileNotFoundError(f'Stage {stage} must finish and write its report before the next stage: {path}')
    return path


def publish_once(path, report):
    if path.exists():
        if path.read_text(encoding='utf-8') != report:
            raise ValueError(f'Completed stage report differs at {path}')
    else:
        temporary = path.with_suffix('.md.tmp')
        temporary.write_text(report, encoding='utf-8')
        temporary.replace(path)


def expected_units(stage):
    return {(unit.reranker, unit.system, unit.mode, unit.fold): unit.filename for unit in plan_stage(stage)}


def verify_unit(unit, path, stage, qids, folds, allowed, provenance):
    design = unit['design']
    key = tuple(design[name] for name in ('reranker', 'system', 'mode', 'fold'))
    budgets = design['budgets']
    budget_shapes = (list(BUDGETS), ['topup']) if stage == 4 else (list(BUDGETS),)
    if (allowed.get(key) != path.name or design['stage'] != stage or budgets not in budget_shapes
            or any(design[field] != value for field, value in provenance.items())):
        raise ValueError(f'Unexpected stage, unit or budgets at {path}')
    fold = key[-1]
    expected_qids = qids if fold is None else folds[fold]['test']
    actual_qids = [row['qid'] for row in unit['rows']]
    if (actual_qids != expected_qids or design['question_ids'] != expected_qids
            or any(set(row['budgets']) != set(budgets) for row in unit['rows'])):
        raise ValueError(f'Ranking qids or budgets do not match the frozen cohort at {path}')
    runtime = unit['runtime']
    pair_parts = [runtime[field] for field in ('archived_pairs', 'staged_pairs', 'new_pairs')]
    if (not math.isfinite(runtime['gpu_job_wall_seconds']) or runtime['gpu_job_wall_seconds'] < 0
            or any(type(value) is not int or value < 0 for value in pair_parts)
            or sum(pair_parts) != runtime['requested_pairs']):
        raise ValueError(f'Invalid runtime in {path}')
    return key, budgets


def question_metrics(qid, name, item, chunks, facts, evaluate, *, primary=False):
    ids = item['ids@10']
    retrieved = validated_texts(qid, name, ids, chunks, 10)
    if item['ids@6'] != ids[:6] or primary and len(ids) != 10:
        raise ValueError(f'Qid {qid}, {name} has invalid top-up or prefix ranks')
    found = facts_found(retrieved, facts, 10)
    values = {**evaluate([retrieved], [facts]), 'complete@10': int(all(found)),
              'complete@6': int(all(facts_found(retrieved, facts, 6))), 'recall@10': sum(found) / len(found)}
    return [values[metric] for metric in METRICS]


def score_row(row, budget, name, chunks, query, evaluate):
    item = row['budgets'][budget]
    qid = row['qid']
    facts = gold_facts(query)
    if row['question_type'] != query['question_type'] or not facts:
        raise ValueError(f'Unexpected question type or empty gold facts for qid {qid}')
    values = question_metrics(qid, name, item, chunks, facts, evaluate, primary=budget == 'topup')
    delivered = {k: len(item[f'ids@{k}']) for k in (10, 6)}
    filled = {k: item[f'topup@{k}'] for k in (10, 6)}
    if (any(type(n) is not int or not 0 <= n <= delivered[k] for k, n in filled.items())
            or budget == 'no_topup' and any(filled.values()) or filled[6] != max(0, filled[10] - 4)):
        raise ValueError(f'Invalid top-up count for qid {qid}, {name}')
    timing = {key: item[key] if key == 'selection_seconds' else row[key] for key in TIMES}
    if any(not math.isfinite(value) or value < 0 for value in timing.values()):
        raise ValueError(f'Invalid timing for qid {qid}, {name}')
    retrieval_seconds = sum(timing[key] for key in TIMES[1:])
    total_seconds = timing['split_seconds'] + retrieval_seconds
    if (not math.isclose(retrieval_seconds, item['seconds'], abs_tol=1e-8)
            or not math.isclose(total_seconds, item['seconds_with_split'], abs_tol=1e-8)):
        raise ValueError(f'Component times do not add up for qid {qid}, {name}')
    if type(row['fallback']) is not bool or type(row['pairs']) is not int or row['pairs'] < 0:
        raise ValueError(f'Invalid fallback or pair count for qid {qid}, {name}')
    return {'metrics': values, 'short': {k: delivered[k] < k for k in (10, 6)}, 'topup': filled,
            'times': {**timing, 'seconds_with_split': total_seconds},
            'pairs': row['pairs'], 'fallback': row['fallback']}


def read_rankings(stage, qids, folds, queries, chunks, evaluate, out=OUT):
    paths = sorted((out / f'stage{stage}_rankings').glob('*.json'))
    units, scored, runtime = set(), {}, {}
    expected = expected_units(stage)
    previous = require_report(stage - 1, out)
    provenance = {'preceding_report': {'name': previous.name, 'sha256': sha(previous)},
                  'candidate_sha256': sha(out / 'stage0_matched_candidates.json'),
                  'folds_sha256': sha(CV / 'folds.json'), 'cap': 2, 'cutoffs': [10, 6]}
    for path in paths:
        unit = load_json(path)
        key, budgets = verify_unit(unit, path, stage, qids, folds, expected, provenance)
        reranker, _, _, fold = key
        if fold is not None:
            choice_path = out / fold / 'selection.json'
            chosen = load_json(choice_path)[f'selected_{reranker}']
            if (unit['design']['selection_sha256'] != sha(choice_path)
                    or any(unit['design'][field] != chosen[field] for field in ('adapter', 'adapter_sha256'))):
                raise ValueError(f'Rankings do not use the selected model for {fold} at {path}')
        if key in units:
            raise ValueError(f'Duplicate ranking unit at {path}')
        units.add(key)
        runtime[path.name] = {'sha256': sha(path), **unit['runtime']}
        for budget in budgets:
            name = condition(*key[:3], budget)
            combined = scored.setdefault(name, {})
            for row in unit['rows']:
                qid = row['qid']
                if qid in combined:
                    raise ValueError(f'Multiple fitted predictions for qid {qid}, {name}')
                combined[qid] = score_row(row, budget, name, chunks, queries[qid], evaluate)
    if units != expected.keys() or any(sorted(records) != qids for records in scored.values()):
        raise ValueError(f'Stage {stage} rankings are incomplete, missing units {sorted(expected.keys() - units)}')
    return scored, runtime


def legacy_scores(qids, queries, chunks, evaluate, out=OUT):
    sources = (('rules', 'C', 'step1_rankings.json'), ('few_dpo', 'few_dpo', 'dpo_c_rankings.json'))
    data, hashes = {}, {}
    for system, system_key, filename in sources:
        name = condition('legacy', system, 'C', 'no_topup')
        path = out.parent / filename
        rows = load_json(path)['rows']
        if [item['qid'] for item in rows] != qids:
            raise ValueError(f'Earlier rankings have different question IDs at {path}')
        data[name] = np.array([question_metrics(qid, name, row['systems'][system_key], chunks,
                                                gold_facts(queries[qid]), evaluate)
                               for qid, row in zip(qids, rows, strict=True)])
        hashes[filename] = sha(path)
    return data, hashes


def comparison_pairs(stage, keys):
    pairs = []
    for budget in BUDGETS:
        base = lambda system, mode: condition('base', system, mode, budget)
        plain = lambda system: condition('none', system, 'A', budget)
        tuned = lambda reranker, system, mode: condition(reranker, system, mode, budget)
        if stage == 2:
            pairs.extend((base(f'{prompt}_dpo', 'C'), base(f'{prompt}_base', 'C')) for prompt in ('zero', 'few'))
            pairs.append((base('few_dpo', 'B'), base('few_base', 'B')))
            pairs.extend((base('few_dpo', mode), base('rules', mode)) for mode in ('B', 'C'))
            pairs.extend((base(system, 'C'), base(system, 'B')) for system in ('rules', 'few_dpo'))
            pairs.extend((base(system, 'C'), condition('legacy', system, 'C', 'no_topup'))
                         for system in ('rules', 'few_dpo'))
        elif stage == 3:
            pairs.extend((plain(f'{prompt}_dpo'), plain(f'{prompt}_base')) for prompt in ('zero', 'few'))
            pairs.append((plain('few_dpo'), plain('rules')))
            pairs.extend((plain(system), base(system, 'C')) for system in ('rules', 'few_dpo'))
        else:
            if tuned('dpo', 'rules', 'B') not in keys and budget == 'no_topup':
                continue
            pairs.extend((tuned(reranker, system, mode), base(system, mode)) for reranker in ('dpo', 'bt')
                         for system in ('rules', 'few_dpo') for mode in ('B', 'C'))
            pairs.extend((tuned('dpo', system, mode), tuned('bt', system, mode))
                         for system in ('rules', 'few_dpo') for mode in ('B', 'C'))
            pairs.extend((tuned(reranker, 'few_dpo', mode), tuned(reranker, 'rules', mode))
                         for reranker in ('dpo', 'bt') for mode in ('B', 'C'))
            if tuned('dpo', 'few_base', 'C') in keys:
                pairs.append((tuned('dpo', 'few_dpo', 'C'), tuned('dpo', 'few_base', 'C')))
    if {key for pair in pairs for key in pair} - keys:
        raise ValueError(f'Stage {stage} rankings are missing a paired comparison condition')
    return pairs


def stratum_indexes(qids, cohort, folds):
    index = {qid: i for i, qid in enumerate(qids)}
    cohort = set(cohort)
    by_fold = {name: [index[qid] for qid in folds[name]['test'] if qid in cohort] for name in FOLDS}
    if sum(map(len, by_fold.values())) != len(cohort):
        raise ValueError('Questions must belong to exactly one outer fold')
    return by_fold


def comparison_key(left, right):
    return f'{left}__vs__{right}'


def paired(left, right, panel):
    differences = left - right
    return paired_intervals([differences[positions] for positions in panel.values()])


def describe(records):
    arrays = np.array([row['metrics'] for row in records])
    by_cut = (10, 6)
    return {'metrics': dict(zip(METRICS, arrays.mean(axis=0).tolist(), strict=True)),
            'short_counts': {str(k): sum(row['short'][k] for row in records) for k in by_cut},
            'topup_counts': {str(k): sum(row['topup'][k] > 0 for row in records) for k in by_cut},
            'topup_chunks': {str(k): sum(row['topup'][k] for row in records) for k in by_cut},
            'fallback_count': sum(row['fallback'] for row in records), 'pairs_per_question': fmean(
                row['pairs'] for row in records),
            'seconds_per_question': {name: fmean(row['times'][name] for row in records)
                                     for name in (*TIMES, 'seconds_with_split')}}


def load_prior(stage, qids, out):
    report = require_report(stage, out)
    data = load_json(metrics_path(stage, out))
    if data['stage'] != stage or data['question_ids'] != qids or tuple(data['metrics']) != METRICS:
        raise ValueError(f'Stage {stage} metrics do not match the frozen questions and metric order')
    return data, sha(report)


def system_order(name):
    reranker, system, mode, budget = name.split('/')
    return BUDGETS.index(budget), SYSTEMS.index(system), mode, reranker


def calculate_stage(stage, out=OUT):
    previous = require_report(stage - 1, out)
    queries, chunks, manifest = load_queries(), load_chunks(), load_json(CV / 'folds.json')
    cohorts = evaluation_sets(queries, manifest)
    qids, folds = cohorts['cv_eligible'], manifest['folds']
    evaluate = runpy.run_path(str(UPSTREAM))['calculate_metrics']
    scored, runtime = read_rankings(stage, qids, folds, queries, chunks, evaluate, out)
    scores = {name: np.array([records[qid]['metrics'] for qid in qids]) for name, records in scored.items()}
    if stage == 2:
        references, hashes = legacy_scores(qids, queries, chunks, evaluate, out)
    else:
        base, report_hash = load_prior(2, qids, out)
        references = {name: np.array(rows) for name, rows in base['question_scores'].items()}
        hashes = {'STAGE2_REPORT.md': report_hash, 'stage2_metrics.json': sha(metrics_path(2, out))}
    all_scores = scores | references
    comparisons = comparison_pairs(stage, all_scores.keys())
    panels = {}
    for cohort, subset in cohorts.items():
        panel = stratum_indexes(qids, subset, folds)
        panels[cohort] = {'n': len(subset), 'fold_counts': {name: len(index) for name, index in panel.items()},
                          'systems': {name: describe([scored[name][qid] for qid in subset])
                                      for name in sorted(scored, key=system_order)},
                          'paired95': {comparison_key(left, right): {'left': left, 'right': right,
                                       'metrics': paired(all_scores[left], all_scores[right], panel)}
                                       for left, right in comparisons}}
    return {'stage': stage, 'question_ids': qids, 'metrics': list(METRICS), 'runtime': runtime,
            'upstream_evaluator_commit': '3dd4d4e', 'bootstrap': {'draws': BOOTSTRAPS, 'seed': BOOTSTRAP_SEED,
                'strata': 'outer CV fold'}, 'prior_report_sha256': sha(previous),
            'reference_sha256': hashes, 'results': panels,
            'question_scores': {name: array.tolist() for name, array in scores.items()}}


def interval_cell(interval):
    center, low, high = (100 * val for val in interval)
    return f'{center:+.2f} [{low:+.2f}, {high:+.2f}]'


def cutoff_cell(counts):
    return f"{counts['10']:,} / {counts['6']:,}"


def cohort_tables(summary):
    header = ' | '.join(METRICS)
    separator = '|---|' + '---:|' * len(METRICS)
    lines = [f'| System | {header} |', separator]
    for name, system in summary['systems'].items():
        metrics = ' | '.join(f'{system["metrics"][key]:.4f}' for key in METRICS)
        lines.append(f'| {label(name)} | {metrics} |')
    lines.extend(['', f'| Paired comparison | {header} |', separator])
    for comparison in summary['paired95'].values():
        cells = ' | '.join(interval_cell(comparison['metrics'][key]) for key in METRICS)
        lines.append(f"| {label(comparison['left'])} vs {label(comparison['right'])} | {cells} |")
    lines.extend(['', '| System | Short K10 / K6 | Topped-up questions K10 / K6 | Topped-up chunks K10 / K6 | '
                  'Fallback | Split (s) | Candidate prep (s) | Reranking (s) | Selection (s) | Total (s) | '
                  'Pairs per question |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for name, system in summary['systems'].items():
        counts = ' | '.join(cutoff_cell(system[key]) for key in ('short_counts', 'topup_counts', 'topup_chunks'))
        seconds = ' | '.join(f"{system['seconds_per_question'][key]:.6f}" for key in (*TIMES, 'seconds_with_split'))
        lines.append(f"| {label(name)} | {counts} | {system['fallback_count']:,} | {seconds} | "
                     f"{system['pairs_per_question']:.2f} |")
    return lines


def render_stage(data):
    stage = data['stage']
    lines = [f"# Stage {stage} {TITLES[stage]}", '',
             'The fixed 1,574-question test subset is drawn from the same 2,251 out-of-fold predictions. '
             'All systems use the Stage 0 whole-question and sub-query candidate lists, with a maximum of '
             'two chunks per article. K=6 is the prefix of the corresponding K=10 result. In the primary '
             'setting, the original whole-question backfill supplies any shortfall after selection. '
             'Complete@K requires every gold fact. Hits@K requires at least one fact. Hits, MAP and MRR use '
             'the evaluator at commit `3dd4d4e`. [Evaluator](../../hybrid_claims/verification/upstream_3dd4d4e/retrieval_evaluate.py)', '',
             'The paired comparisons show differences on the 0–100 scale with 95% percentile intervals. '
             'Each interval uses 10,000 question resamples within the two outer folds with seed 13. '
             'The same questions are resampled for both systems. These intervals represent variation in '
             'questions for the fitted fold models.', '',
             'Per-question timing combines the saved LLM generation times, candidate preparation with '
             'cached retrieval, amortized reranker time, and selection. Cached scores carry the timing '
             'recorded when each pair was first scored. Recorded GPU work below sums completed new scoring '
             'calls and can omit work from interrupted calls.', '']
    if stage == 2:
        lines.extend(['B reranks the union against the original question. C reranks each list against its '
                      'own text, then takes turns among the lists. The earlier lexical controls used BM25-only '
                      'sub-searches, a cropped whole-question list, and no top-up. The comparison against '
                      'earlier results includes those candidate-list changes. [Earlier evaluation](../DPO_C_REPORT.md)', ''])
    elif stage == 3:
        lines.extend(['A takes turns among the unreranked lists. The top-up setting reproduces the retrieval '
                      'policy used for the splitter’s DPO reward. The C reference uses the same matched lists '
                      'with the base reranker. [Base reranker results](STAGE2_REPORT.md)', ''])
    else:
        lines.extend(['The selected adapters were chosen per outer fold using held-out complete@10. '
                      'Each test question used the adapter selected for its fold. Few-shot untrained splitting '
                      'under DPO reranker C supplies the comparison needed to measure the splitter’s own gain. '
                      '[Adapter selection](STAGE1_REPORT.md)', ''])
    runtime = list(data['runtime'].values())
    gpu_hours = sum(unit['gpu_job_wall_seconds'] for unit in runtime) / 3600
    fresh = sum(unit.get('new_pairs', 0) for unit in runtime)
    shared = sum(unit.get('archived_pairs', 0) + unit.get('staged_pairs', 0) for unit in runtime)
    lines.extend([f'Recorded GPU work was **{gpu_hours:.3f} hours**. Completed scoring calls computed '
                  f'{fresh:,} new scores and reused {shared:,} pair lookups across evaluation units.', ''])
    for cohort in ('cv_eligible', 'seed13_test'):
        summary = data['results'][cohort]
        lines.extend([f"## {SPLIT_NAMES[cohort]} ({summary['n']:,})", '', *cohort_tables(summary), ''])
    lines.extend([f'[Metrics and paired intervals](stage{stage}_metrics.json) · '
                  f'[Ranking artifacts](stage{stage}_rankings) · [Stage 0 checks](STAGE0_REPORT.md)', ''])
    return '\n'.join(lines)


def write_stage(stage, out=OUT):
    previous = require_report(stage - 1, out)
    destination = metrics_path(stage, out)
    if destination.exists():
        data = load_json(destination)
        if data['stage'] != stage or data['prior_report_sha256'] != sha(previous):
            raise ValueError(f'Existing Stage {stage} metrics refer to a different report gate')
        for name, runtime in data['runtime'].items():
            if sha(out / f'stage{stage}_rankings' / name) != runtime['sha256']:
                raise ValueError(f'Existing Stage {stage} metrics refer to changed ranks at {name}')
    else:
        data = calculate_stage(stage, out)
        write_json(destination, data)
    path = report_path(stage, out)
    publish_once(path, render_stage(data))
    return path


def get_interval(stage, cohort, left, right, metric):
    key = comparison_key(left, right)
    return stage['results'][cohort]['paired95'][key]['metrics'][metric]


def outcome(delta):
    if math.isclose(delta, 0, abs_tol=1e-12):
        return 'Ties'
    return 'Beats' if delta > 0 else 'Loses to'


DECISIONS = ((3, 'none', 'A'), (2, 'base', 'B'), (2, 'base', 'C'), (4, 'dpo', 'B'), (4, 'dpo', 'C'))
GAIN_SETTINGS = (DECISIONS[0], DECISIONS[1], DECISIONS[2], DECISIONS[-1])


def decision_rows(stages, cohorts):
    lines = ['| Questions | Setting | Complete@10 difference | Hits@4 difference | MRR@10 difference | '
             'Rule time (s/q) | Few-shot DPO time (s/q) | Few-shot DPO vs rules |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    for cohort in cohorts:
        for number, reranker, mode in DECISIONS:
            left, right = (condition(reranker, system, mode) for system in ('few_dpo', 'rules'))
            summary = stages[number]['results'][cohort]
            systems = summary['systems']
            few_seconds, rule_seconds = (systems[key]['seconds_per_question']['seconds_with_split']
                                         for key in (left, right))
            intervals = [get_interval(stages[number], cohort, left, right, metric) for metric in DECISION_METRICS]
            cells = ' | '.join(interval_cell(iv) for iv in intervals)
            decision = outcome(intervals[0][0])
            lines.append(f"| {SPLIT_NAMES[cohort]} ({summary['n']:,}) | Stage {number} {mode}, "
                         f'{RERANKER_LABELS[reranker]} | {cells} | {rule_seconds:.4f} | '
                         f'{few_seconds:.4f} | {decision} rules |')
    return lines


def gain_rows(stages, cohort, panel):
    lines = ['| Setting | Complete@10 gain over untrained few-shot | Change vs no reranker |',
             '|---|---:|---:|']
    gains = []
    for number, reranker, mode in GAIN_SETTINGS:
        data = stages[number]
        left, right = (condition(reranker, system, mode) for system in ('few_dpo', 'few_base'))
        pair = get_interval(data, cohort, left, right, 'complete@10')
        left_scores, right_scores = (np.array(data['question_scores'][key]) for key in (left, right))
        delta = left_scores - right_scores
        if not gains:
            anchor = delta
            change = '—'
        else:
            change = interval_cell(paired(delta, anchor, panel)['complete@10'])
        setting = f'Stage {number} {mode}, {RERANKER_LABELS[reranker]}'
        lines.append(f'| {setting} | {interval_cell(pair)} | {change} |')
        gains.append((setting, pair[0]))
    largest = max(value for _, value in gains)
    return lines, ' and '.join(name for name, value in gains if math.isclose(value, largest, abs_tol=1e-12))


def training_gpu_seconds(out):
    seconds = 0.0
    for name in FOLDS:
        folder = out / name
        generation = load_json(folder / 'training_candidates.json')
        groups = load_json(folder / 'groups.json')
        selection = load_json(folder / 'selection.json')
        disabled = load_json(folder / 'disabled_adapter.json')
        seconds += (generation['generation_batch_seconds'] + groups['cache_runtime']['gpu_job_wall_seconds']
                    + sum(load_json(folder / variant / 'trial.json')['seconds'] for variant in ('dpo_01', 'dpo_10', 'bt'))
                    + sum(trial['runtime']['gpu_job_wall_seconds'] for trial in selection['trials'])
                    + sum(item['gpu_job_wall_seconds'] for item in disabled['checks'].values()))
    return seconds


def append_report(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    return ['#' + line if line.startswith('#') else line for line in lines]


def render_final(stages, manifest, out=OUT):
    qids, folds = manifest['eligible_qids'], manifest['folds']
    queries = load_queries()
    cohorts = evaluation_sets(queries, manifest)
    lines = ['# Staged MultiHop-RAG reranker experiments', '',
             'The decision tables use the matched candidate lists, cap two, and primary top-up. '
             'Differences and their paired 95% intervals are in points on the 0–100 scale. '
             'Win and loss labels use the point estimate. The intervals show whether the observed gap '
             'is distinguishable from zero at this level. Latencies are recorded component means per question.', '',
             *decision_rows(stages, ('cv_eligible', 'seed13_test')), '']
    for cohort in ('cv_eligible', 'seed13_test'):
        panel = stratum_indexes(qids, cohorts[cohort], folds)
        gains, largest = gain_rows(stages, cohort, panel)
        lines.extend([f"## Splitter gains on {SPLIT_NAMES[cohort].lower()} ({len(cohorts[cohort]):,})", '',
                      'Few-shot splitter DPO gain over its matched untrained splitter, using complete@10.', '',
                      *gains, '', f'The largest observed gain was under {largest}.', ''])
    primary = stages[4]
    tuned_left, tuned_right = (condition('dpo', system, 'C') for system in ('few_dpo', 'rules'))
    delta, low, high = get_interval(primary, 'cv_eligible', tuned_left, tuned_right, 'complete@10')
    lines.extend(['## Few-shot splitter comparison', '',
                  'Under the trained DPO reranker with per-list selection C, the pooled few-shot '
                  f'DPO splitter vs rules difference was {100 * delta:+.2f} points in complete@10 '
                  f'(95% CI {100 * low:+.2f} to {100 * high:+.2f}).', ''])
    hours = {1: training_gpu_seconds(out) / 3600, **{number: sum(
        unit['gpu_job_wall_seconds'] for unit in stages[number]['runtime'].values()) / 3600 for number in (2, 3, 4)}}
    lines.extend(['## Recorded GPU work', '',
                  '| Stage | GPU hours |', '|---|---:|', '| Stage 0 | 0.000 |',
                  *(f'| Stage {number} | {hours[number]:.3f} |' for number in (1, 2, 3, 4)),
                  '| Stage 5 | 0.000 |', f'| Total recorded | {sum(hours.values()):.3f} |', '',
                  'The total uses saved timings for completed decoder batches, base scoring, reranker training, '
                  'validation, reference checks, and new evaluation scoring. Mixed CPU/GPU candidate build time '
                  'appears in the individual stage reports. Interrupted attempts may add unrecorded work.', '',
                  '[Stage 0](STAGE0_REPORT.md) · [Stage 1](STAGE1_REPORT.md) · [Stage 2](STAGE2_REPORT.md) · '
                  '[Stage 3](STAGE3_REPORT.md) · [Stage 4](STAGE4_REPORT.md)', '',
                  '[List and top-up tests](test_stage0.py) · [Preference group tests](test_stage1_pairs.py) · '
                  '[Reranker loss tests](test_stage1_losses.py) · [Training batch tests](test_stage1_pair_batch.py)', ''])
    sources = [report_path(number, out) for number in (0, 1)] + [out / 'STAGE1_SELECTION.md'] + [
        report_path(number, out) for number in (2, 3, 4)]
    for source in sources:
        lines.extend([*append_report(source), ''])
    return '\n'.join(lines)


def write_final(out=OUT):
    for number in (0, 1, 2, 3, 4):
        require_report(number, out)
    manifest = load_json(CV / 'folds.json')
    stages = {number: load_prior(number, manifest['eligible_qids'], out)[0] for number in (2, 3, 4)}
    for number, data in stages.items():
        if data['prior_report_sha256'] != sha(report_path(number - 1, out)):
            raise ValueError(f'Stage {number} does not match the preceding report gate')
    path = report_path(5, out)
    publish_once(path, render_final(stages, manifest, out))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=int, choices=(2, 3, 4, 5), required=True)
    stage = parser.parse_args().stage
    path = write_final() if stage == 5 else write_stage(stage)
    print(f'Wrote {path}', flush=True)


if __name__ == '__main__':
    main()
