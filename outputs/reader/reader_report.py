"""Score a completed reader experiment without loading the model."""

from collections import Counter
from hashlib import file_digest
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))

from common.data import gold_facts, load_json, load_queries, split_queries


LABELS = {'no_context': 'No context', 'bge': 'BGE dense', 'rules': 'Rules + C + DPO reranker',
          'final': 'FINAL', 'gold': 'Gold evidence'}
RETRIEVAL_ROWS = ('bge', 'rules', 'final', 'gold')
FOLDS = ('fold_1', 'fold_2')
TYPES = ('inference_query', 'comparison_query', 'temporal_query')
BUDGETS = (10, 6)
PASSES = (('no_context', 0), *((system, k) for k in BUDGETS for system in RETRIEVAL_ROWS))
METRICS = {'em': 'EM', 'f1': 'F1', 'contains_accuracy': 'Contains accuracy', 'grounded_em': 'Grounded EM'}
BOOTSTRAP_SEED = 13
BOOTSTRAPS = 10_000
COHORTS = {'pooled': 2251, 'fixed_test': 1574, 'sample': 600}
ORIGINAL_INPUT_LIMIT = 4096
APPROVED_INPUT_LIMIT = 4116
FORMAT_POLICY = {'no_context': 'first nonempty line, optional Answer: label', 'max_words': 12,
                 'minimum_format_rate': 0.95}


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def pass_name(system, k):
    return f'{system}_K{k or 10}'


def label(system, k):
    return f'{LABELS[system]} (K={k})' if k else LABELS[system]


def checked_contexts(context_data, sample):
    from reader_contexts import sample_stratified

    queries = load_queries()
    manifest = load_json(ROOT / 'outputs' / 'split_training' / 'cv' / 'folds.json')
    fold_by_qid = {qid: fold for fold in FOLDS for qid in manifest['folds'][fold]['test']}
    _, fixed = split_queries(queries, seed=13)
    fixed = {qid for qid in fixed if queries[qid]['question_type'] in TYPES}
    rows = context_data['rows']
    qids = [row['qid'] for row in rows]
    if (sample['seed'] != 13 or sample['n'] != COHORTS['sample'] or len(qids) != COHORTS['sample']
            or sorted(qids) != sorted(set(qids)) or sorted(qids) != sorted(sample['qids'])
            or not set(qids) <= fixed or len(fixed) != COHORTS['fixed_test']
            or len(fold_by_qid) != COHORTS['pooled']):
        raise ValueError('Reader contexts must cover the exact 600 sampled fixed-test question IDs')
    chunks = context_data['chunks']
    for row in rows:
        qid = row['qid']
        query = queries[qid]
        if (type(qid) is not int or row['fold'] != fold_by_qid[qid] or row['query'] != query['query']
                or row['answer'] != query['answer'] or row['question_type'] != query['question_type']
                or row['gold_facts'] != gold_facts(query) or not row['gold_facts']
                or row['contexts'].keys() != LABELS.keys() or row['contexts']['no_context']):
            raise ValueError(f'Bad benchmark fields or fold provenance for QID {qid}')
        for system in RETRIEVAL_ROWS:
            ids = row['contexts'][system]
            if (len(ids) != 10 or len(set(ids)) != 10
                    or any(type(cid) is not int or str(cid) not in chunks for cid in ids)):
                raise ValueError(f'Bad context in {system} for QID {qid}')
    if sample != sample_stratified(sorted(fixed), queries, fold_by_qid, COHORTS['sample'], BOOTSTRAP_SEED):
        raise ValueError('Saved sample differs from the seed-13 stratified draw')
    check_coverage(context_data['coverage'])
    return sorted(rows, key=lambda row: row['qid'])


def check_coverage(coverage):
    targets = {('pooled', 'rules', 10): 0.4789, ('pooled', 'rules', 6): 0.4358,
               ('pooled', 'final', 10): 0.4944, ('pooled', 'final', 6): 0.4576,
               ('fixed_test', 'bge', 10): 0.0807}
    if coverage.keys() != COHORTS.keys():
        raise ValueError('Coverage is missing one or more experiment cohorts')
    for key, n in COHORTS.items():
        for system in RETRIEVAL_ROWS:
            record = coverage[key][system]
            if record['n'] != n:
                raise ValueError(f'Wrong denominator for {system}, {key} coverage')
            for k in BUDGETS:
                count, value = record[f'complete_count@{k}'], record[f'complete@{k}']
                target = targets.get((key, system, k))
                if (type(count) is not int or not 0 <= count <= n or not isclose(value, count / n, abs_tol=1e-12)
                        or target is not None and round(value, 4) != target):
                    raise ValueError(f'Archived {system}, {key} complete@{k} fails the coverage check')


def read_cache(path, expected, input_limit):
    rows = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            qid = row['qid']
            valid_counts = (type(row['input_tokens']) is int and 0 < row['input_tokens'] <= input_limit
                            and type(row['generated_tokens']) is int and 0 <= row['generated_tokens'] <= 48)
            prompt_hash = row['prompt_sha256']
            if (type(qid) is not int or qid not in expected or qid in rows or not valid_counts
                    or not isinstance(prompt_hash, str) or len(prompt_hash) != 64
                    or any(c not in '0123456789abcdef' for c in prompt_hash)
                    or not isinstance(row['output'], str) or '<think>' in row['output'].casefold()
                    or row.get('think', False)
                    or type(row['seconds']) not in (int, float) or not isfinite(row['seconds']) or row['seconds'] < 0
                    or type(row['reused']) is not bool or row['finish_reason'] not in ('eos', 'length')):
                raise ValueError(f'Unexpected cache row for QID {qid} in {path}')
            rows[qid] = row
    if rows.keys() != expected:
        raise ValueError(f'Missing reader cache rows for {len(expected - rows.keys())} questions at {path}')
    return rows


def score_pass(rows, chunks, cache, system, k, expected_coverage):
    from reader_scoring import score

    scores = []
    for row in rows:
        qid = row['qid']
        run = cache[qid]
        ids = row['contexts'][system][:k]
        result = score(run['output'], row['answer'], row['gold_facts'], [chunks[str(cid)]['text'] for cid in ids])
        scores.append({'qid': qid, 'system': system, 'k': k, 'fold': row['fold'],
                       'question_type': row['question_type'], 'chunk_ids': ids,
                       **result, **{key: run[key] for key in ('input_tokens', 'generated_tokens', 'seconds',
                                                             'reused', 'finish_reason', 'prompt_sha256')}})
    expected = expected_coverage.get(system, {}).get(f'complete_count@{k}', 0)
    if sum(row['complete'] for row in scores) != expected:
        raise ValueError(f'Scored {label(system, k)} retrieved evidence differs from the archived sample audit')
    if not k and any(row['grounded_em'] or row['valid_citations'] for row in scores):
        raise ValueError('No-context scores cannot count as grounded or use valid citations')
    return scores


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows):
    n = len(rows)
    fields = (*METRICS, 'complete', 'format_compliant', 'abstention', 'valid_citations', 'input_tokens',
              'generated_tokens')
    totals = {metric: rate(sum(row[metric] for row in rows), n) for metric in fields}
    supporting = sum(row['supporting_citations'] for row in rows)
    valid = sum(row['valid_citations'] for row in rows)
    invalid = sum(row['invalid_citations'] for row in rows)
    emitted = sum(row['citation_occurrences'] for row in rows)
    new = [row for row in rows if not row['reused']]
    recorded_seconds = sum(row['seconds'] for row in new)
    return {'n': n, **totals, 'citation_precision': rate(supporting, valid),
            'invalid_citation_rate': rate(invalid, emitted), 'invalid_citation_questions':
            rate(sum(row['invalid_citations'] > 0 for row in rows), n), 'invalid_citations': invalid,
            'citation_occurrences': emitted, 'generated_questions': len(new), 'reused_questions': n - len(new),
            'generated_batch_seconds': recorded_seconds, 'generation_gpu_hours': recorded_seconds / 3600,
            'seconds_per_question': rate(sum(row['seconds'] for row in rows), n),
            'new_gpu_seconds_per_question': rate(recorded_seconds, n), 'seconds_per_generated_question':
            rate(recorded_seconds, len(new)), 'finish_reasons': dict(Counter(row['finish_reason'] for row in rows))}


def summarize_pass(rows, system, k):
    data = {'system': system, 'k': k, 'overall': summarize(rows),
            'by_question_type': {kind: summarize([row for row in rows if row['question_type'] == kind])
                                 for kind in TYPES}}
    if system in ('bge', 'rules', 'final'):
        data['by_context_coverage'] = {state: summarize([row for row in rows if bool(row['complete']) == complete])
                                       for state, complete in (('complete', True), ('incomplete', False))}
    return data


def comparison_pairs():
    for k in BUDGETS:
        yield ('final', k), ('rules', k)
        yield ('final', k), ('bge', k)
        yield ('rules', k), ('bge', k)
        for system in RETRIEVAL_ROWS:
            yield (system, k), ('no_context', 0)
        yield ('gold', k), ('final', k)
    for system in RETRIEVAL_ROWS:
        yield (system, 6), (system, 10)


def paired_intervals(left, right, fold_positions):
    deltas = left - right
    groups = [deltas[positions] for positions in fold_positions]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = []
    for start in range(0, BOOTSTRAPS, 250):
        count = min(250, BOOTSTRAPS - start)
        sums = [group[rng.integers(len(group), size=(count, len(group)))].sum(axis=1) for group in groups]
        means.append(sum(sums) / len(deltas))
    bounds = np.quantile(np.concatenate(means), (0.025, 0.975), axis=0)
    return {metric: {'delta_pp': float(delta * 100), 'lo_pp': float(lo * 100), 'hi_pp': float(hi * 100),
                     'width_pp': float((hi - lo) * 100)}
            for metric, delta, lo, hi in zip(METRICS, deltas.mean(axis=0), *bounds, strict=True)}


def compare(scores, rows):
    qids = [row['qid'] for row in rows]
    fold_positions = [[i for i, row in enumerate(rows) if row['fold'] == fold] for fold in FOLDS]
    if not all(fold_positions) or any([row['qid'] for row in records] != qids for records in scores.values()):
        raise ValueError('Results must contain the same paired questions in both outer folds')
    arrays = {key: np.array([[row[metric] for metric in METRICS] for row in records], dtype=float)
              for key, records in scores.items()}
    results = []
    for left, right in comparison_pairs():
        results.append({'left': pass_name(*left), 'right': pass_name(*right),
                        'label': f'{label(*left)} vs {label(*right)}',
                        'metrics': paired_intervals(arrays[left], arrays[right], fold_positions)})
    return results


def yes_baseline(rows):
    from reader_scoring import normalize_answer

    labels = Counter(normalize_answer(row['answer']) for row in rows)
    yes, no = labels['yes'], labels['no']
    return {'n': yes + no, 'yes': yes, 'no': no, 'always_yes_accuracy': rate(yes, yes + no)}


def percent(value):
    return '—' if value is None else f'{value:.2%}'


def number(value, digits=2):
    return '—' if value is None else f'{value:.{digits}f}'


def interval(row):
    return f'{row["delta_pp"]:+.2f} [{row["lo_pp"]:+.2f}, {row["hi_pp"]:+.2f}]'


def table(headers, rows):
    output = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    output.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    return output


def checked_smoke(revised):
    original_path = OUT / 'smoke.json'
    original = load_json(original_path)
    original_rows, revised_rows = original['rows'], revised['rows']
    strict, relaxed = original_rows['no_context'], revised_rows['no_context']
    format_fields = {'passed', 'format_compliant', 'format_rate'}
    if (revised != load_json(OUT / 'smoke_recheck.json')
            or not all((OUT / path).is_file() for path in ('SMOKE_REPORT.md', 'SMOKE_RECHECK.md'))
            or revised['policy'] != FORMAT_POLICY or revised['original_smoke_sha256'] != sha256(original_path)
            or any(revised[key] != value for key, value in original.items() if key not in ('passed', 'rows'))
            or any(revised_rows[row] != original_rows[row] for row in RETRIEVAL_ROWS)
            or any(relaxed[key] != value for key, value in strict.items() if key not in format_fields)
            or relaxed['count'] != 20 or len(revised['qids']) != 20
            or relaxed['format_compliant'] < 19 or relaxed['format_compliant'] > relaxed['count']
            or not isclose(relaxed['format_rate'], relaxed['format_compliant'] / relaxed['count'])):
        raise ValueError('The supplemental smoke check must preserve the original prompts, outputs and retrieval rows')
    return original


def checked_run(path, context_sha256, sample_sha256):
    run = load_json(path)
    revision = run['revision']
    settings = {'max_input_tokens': ORIGINAL_INPUT_LIMIT, 'max_new_tokens': 48, 'enable_thinking': False, 'do_sample': False,
                'padding_side': 'left', 'quantization': '4-bit NF4, double quantization, BF16 compute',
                'batch_sizes': [4, 2, 1], 'passage_metadata': ['source', 'title', 'published_at']}
    expected_passes = {pass_name(*key) for key in PASSES}
    smoke = run['smoke']
    design = smoke['design']
    if (run['model'] != 'Qwen/Qwen3-8B' or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision)
            or not all(isinstance(run['versions'].get(key), str) and run['versions'][key]
                       for key in ('torch', 'transformers', 'bitsandbytes'))
            or any(run['settings'].get(key) != value for key, value in settings.items())
            or run['contexts_sha256'] != context_sha256 or run['sample_ids_sha256'] != sample_sha256
            or smoke['passed'] is not True or smoke['rows'].keys() != LABELS.keys()
            or any(row['passed'] is not True for row in smoke['rows'].values())
            or any(run[key] != value for key, value in design.items())
            or run['passes'].keys() != expected_passes or not isfinite(run['model_load_seconds'])
            or run['model_load_seconds'] < 0):
        raise ValueError(f'Run metadata does not describe the completed frozen-reader experiment at {path}')
    return run, checked_smoke(smoke)


def checked_input_limit(run, path):
    override = load_json(path)
    if (override['original_max_input_tokens'] != ORIGINAL_INPUT_LIMIT
            or override['effective_max_input_tokens'] != APPROVED_INPUT_LIMIT
            or run['effective_max_input_tokens'] != APPROVED_INPUT_LIMIT
            or run['input_limit_override_sha256'] != sha256(path)
            or not isinstance(override['reason'], str) or not override['reason'].strip()):
        raise ValueError('Run input limit differs from the approved 4,116-token exception')
    return override


def check_over_original_limit(caches, override):
    registered = override['prompts_over_original_cap']
    reported = {(row['pass'], row['qid'], row['input_tokens']) for row in registered}
    observed = {(pass_name(*key), row['qid'], row['input_tokens'])
                for key, cache in caches.items() for row in cache.values() if row['input_tokens'] > ORIGINAL_INPUT_LIMIT}
    if (len(registered) != len(reported) or reported != observed
            or any(tokens > APPROVED_INPUT_LIMIT for _, _, tokens in observed)):
        raise ValueError('Saved prompt lengths above the original cap differ from the approved exception')


def check_pass_metadata(meta, summary, rows, generation_sha256, system, k):
    counts = {'row': system, 'k': k or 10, 'rows': summary['n'], 'reused': summary['reused_questions'],
              'new': summary['generated_questions'], 'generation_sha256': generation_sha256}
    inputs = sorted(row['input_tokens'] for row in rows)
    input_stats = {'min': inputs[0], 'median': median(inputs), 'mean': sum(inputs) / len(inputs),
                   'p95': inputs[ceil(0.95 * len(inputs)) - 1], 'max': inputs[-1], 'over_limit_qids': []}
    if (any(meta.get(key) != value for key, value in counts.items())
            or meta['phase_input_tokens'] != input_stats
            or not isclose(meta['gpu_seconds'], summary['generated_batch_seconds'], abs_tol=1e-6)
            or not isfinite(meta['wall_seconds']) or meta['wall_seconds'] < 0):
        raise ValueError(f'Metadata and cache disagree for {label(system, k)}')


def check_reuse(caches):
    def exact_completion(row):
        return tuple(row[key] for key in ('prompt_sha256', 'output', 'input_tokens', 'generated_tokens', 'seconds',
                                           'finish_reason'))

    produced = {exact_completion(row) for cache in caches.values() for row in cache.values() if not row['reused']}
    if any(exact_completion(row) not in produced for cache in caches.values() for row in cache.values() if row['reused']):
        raise ValueError('A reused answer has no matching generated answer under the same prompt hash')


def build_metrics(context_path, sample_path, run_path):
    context_data, sample = load_json(context_path), load_json(sample_path)
    context_hash, sample_hash = sha256(context_path), sha256(sample_path)
    run, original_smoke = checked_run(run_path, context_hash, sample_hash)
    override_path = OUT / 'input_limit_override.json'
    override = checked_input_limit(run, override_path)
    rows = checked_contexts(context_data, sample)
    qids = {row['qid'] for row in rows}
    files = {key: OUT / 'generations' / f'{pass_name(*key)}.jsonl' for key in PASSES}
    caches = {key: read_cache(path, qids, override['effective_max_input_tokens']) for key, path in files.items()}
    check_over_original_limit(caches, override)
    generation_hashes = {key: sha256(path) for key, path in files.items()}
    check_reuse(caches)
    coverage = context_data['coverage']
    scores, summary = {}, {}
    for system, k in PASSES:
        key = system, k
        name = pass_name(*key)
        scores[key] = score_pass(rows, context_data['chunks'], caches[key], system, k, coverage['sample'])
        summary[name] = summarize_pass(scores[key], system, k)
        check_pass_metadata(run['passes'][name], summary[name]['overall'], scores[key], generation_hashes[key], *key)
    metrics = {'model': run['model'], 'revision': run['revision'], 'versions': run['versions'],
               'settings': run['settings'], 'smoke': run['smoke'], 'timing': {'passes': run['passes'],
               'model_load_seconds': run['model_load_seconds'], 'total_generation_gpu_hours':
               sum(item['gpu_seconds'] for item in run['passes'].values()) / 3600},
               'source_sha256': {'contexts.json': context_hash, 'sample_ids.json': sample_hash,
                                 'run_metadata.json': sha256(run_path),
                                 'input_limit_override.json': run['input_limit_override_sha256'],
                                 'smoke.json': sha256(OUT / 'smoke.json'),
                                 'smoke_recheck.json': sha256(OUT / 'smoke_recheck.json'),
                                 **{path.relative_to(OUT).as_posix(): generation_hashes[key]
                                    for key, path in files.items()}},
               'original_smoke_no_context_format_compliant': original_smoke['rows']['no_context']['format_compliant'],
               'input_limit_override': override,
               'provenance': context_data['provenance'], 'retrieval': coverage, 'gold_audit': context_data['gold_audit'],
               'sample_strata': [{key: value for key, value in cell.items() if key != 'qids'} for cell in sample['strata']],
               'always_yes': yes_baseline(rows), 'passes': summary,
               'bootstrap': {'draws': BOOTSTRAPS, 'seed': BOOTSTRAP_SEED, 'strata': 'outer fold', 'unit': 'percentage point'},
               'paired': compare(scores, rows)}
    return metrics, {pass_name(*key): value for key, value in scores.items()}


def pass_label(report):
    return label(report['system'], report['k'])


def answer_cells(row):
    return [percent(row[key]) for key in METRICS]


def citation_cells(row):
    return [number(row['valid_citations']), percent(row['citation_precision']), percent(row['invalid_citation_rate'])]


def retrieval_table(data):
    rows = []
    for system in RETRIEVAL_ROWS:
        for k in BUDGETS:
            key = f'complete@{k}'
            rows.append((LABELS[system], k, *(percent(data[cohort][system][key]) for cohort in COHORTS)))
    return table(('Context', 'K', 'Pooled CV (2,251)', 'Fixed test (1,574)', 'Reader sample (600)'), rows)


def headline(data):
    coverage = data['retrieval']
    gaps = {name: 100 * (info['final']['complete@10'] - info['rules']['complete@10'])
            for name, info in coverage.items()}
    main = next(row for row in data['paired'] if (row['left'], row['right']) == ('final_K10', 'rules_K10'))
    em, grounded = (main['metrics'][key] for key in ('em', 'grounded_em'))
    final_count, rule_count = (coverage['sample'][name]['complete_count@10'] for name in ('final', 'rules'))
    return (f"At K=10, FINAL’s complete-evidence rate exceeded rules by {gaps['pooled']:.2f} percentage points "
            f"across the pooled folds and by {gaps['fixed_test']:.2f} points on the fixed test set. In the reader "
            f"sample, FINAL covered every fact for {final_count} questions and rules for {rule_count} "
            f"({gaps['sample']:+.2f} points). "
            f"On the same 600 questions, FINAL minus rules was **{interval(em)} points for EM** and "
            f"**{interval(grounded)} points for grounded EM**. Treat this comparison as a direction check, "
            f"given the small retrieval gap and interval widths of {em['width_pp']:.2f} and "
            f"{grounded['width_pp']:.2f} points.")


def render_report(data):
    provenance, versions = data['provenance'], data['versions']
    bge_path = provenance['bge_rankings']['path']
    folds = provenance['learned_rankings']
    model = f"`{data['model']}` at `{data['revision']}`"
    packages = ', '.join(f'`{name} {versions[name]}`' for name in ('torch', 'transformers', 'bitsandbytes'))
    yes = data['always_yes']
    smoke_strict = data['original_smoke_no_context_format_compliant']
    smoke_relaxed = data['smoke']['rows']['no_context']['format_compliant']
    override = data['input_limit_override']
    original_limit, effective_limit = (override[f'{name}_max_input_tokens'] for name in ('original', 'effective'))
    exceptions = override['prompts_over_original_cap']
    lines = ['# Reader evaluation on MultiHop-RAG', '', headline(data), '', '## Setup and checks', '',
             f'The frozen reader was {model}, loaded in 4-bit NF4 with double quantization and BF16 compute. '
             f'The run used {packages}, greedy decoding, and the non-thinking chat template. Inputs used left '
             'padding. Generation was limited to 48 new tokens. '
             'The runner began at batch size 4 and could step down to 2 and 1 after a CUDA memory error. '
             'The supplemental smoke checks passed and no scored output contained a `<think>` tag.', '',
             f'The user raised the input limit from {original_limit:,} to {effective_limit:,} tokens for the full run. '
             f'{len(exceptions)} prompts exceeded the original limit. The full run used the exact prompts without '
             'truncation. [Input limit approval and prompt lengths](input_limit_override.json)', '',
             f'The original smoke check accepted {smoke_strict} of 20 no-context outputs under the strict format. '
             f'Rechecking the same cached outputs with the revised no-context rule accepted {smoke_relaxed} of 20. '
             'All smoke prompts and responses were reused from the original run. [Original smoke report](SMOKE_REPORT.md) '
             '· [Supplemental smoke check](SMOKE_RECHECK.md)', '',
             'The reader saw each chunk in retrieval order, numbered from 1, with its article source, title, '
             'publication date, and full saved chunk text. At K=6 it saw the first six chunks of that system’s '
             'K=10 ranking. The no-context reader ran once and serves as the reference for both budgets.', '',
             'The ranked contexts passed the full-cohort checks before sampling. The BGE baseline used '
             'uncapped exact cosine retrieval and reproduced 0.0807 complete@10 on the 1,574 fixed test '
             f'questions. [Saved BGE ranking](../../{bge_path})', '',
             'Rules used the held-out-selected DPO reranker for its outer fold. FINAL used the fold’s '
             'rank-aware few-shot DPO splitter followed by that same reranker. The ranking audit checked '
             'that every sampled question was test-only within its scoring fold. [Context and provenance audit](contexts.json)', '',
             *table(('Outer fold', 'Rules ranking', 'FINAL ranking', 'Reranker adapter'),
                    ((fold, f"[Rules](../../{folds['rules'][fold]['rankings']['path']})",
                      f"[FINAL](../../{folds['final'][fold]['rankings']['path']})",
                      f"`{folds['final'][fold]['adapter']}`") for fold in FOLDS)), '',
             'Seed 13 drew 600 questions proportionally by question type and outer fold. [Sample IDs](sample_ids.json)', '',
             *table(('Outer fold', 'Question type', 'Fixed test', 'Sampled'),
                    ((row['fold'], row['question_type'].removesuffix('_query'), row['population'], row['sampled'])
                     for row in data['sample_strata'])), '',
             '## Complete evidence coverage', '', *retrieval_table(data['retrieval']), '',
             'Gold contexts start with the lowest-ID matching chunk for each fact, with duplicate chunks removed. '
             'The remaining slots use the highest-ranked BGE chunks without a gold fact.', '',
             *table(('Cohort', 'Gold fact instances', 'Unmatched fact instances', 'Questions with an unmatched fact'),
                    ((cohort, row['facts'], row['missing_facts'], row['questions_with_missing_facts'])
                     for cohort, row in data['gold_audit']['cohorts'].items())), '',
             f"The full pooled corpus audit found **{data['gold_audit']['unique_missing_facts']} unique unmatched "
             'gold facts**. Every question with all gold facts present passed complete@10 and complete@6 in '
             'the Gold context.', '', '## Reader scores', '',
             f"Always answering **Yes** scores **{percent(yes['always_yes_accuracy'])}** on the "
             f"{yes['n']} yes/no questions in the sample ({yes['yes']} Yes and {yes['no']} No).", '',
             'EM and F1 use SQuAD normalization. Contains accuracy checks whether the normalized answer contains '
             'the normalized gold answer. Grounded EM requires an exact answer and coverage of all gold facts '
             'by the valid cited chunks. Abstentions count as wrong.', '',
             'For no-context answers, format compliance requires an answer of up to 12 words on the first '
             'nonempty line, with an optional `Answer:` prefix. The retrieval rows require two lines labeled `Answer:` and '
             '`Citations:`.', '',
             *table(('Context', 'Questions', *METRICS.values(), 'Complete', 'Format compliant', 'Abstention'),
                    ((pass_label(item), row['n'], *answer_cells(row), percent(row['complete']),
                      percent(row['format_compliant']), percent(row['abstention']))
                     for item in data['passes'].values() for row in (item['overall'],))), '',
             'Citation counts use distinct valid passage numbers per answer. Precision pools valid cited chunks '
             'across the sample. The invalid rate divides out-of-range citation numbers by all emitted citation '
             'numbers, counting repeated occurrences. A dash marks an empty denominator.', '',
             *table(('Context', 'Citations / q', 'Citation precision', 'Invalid citation rate', 'Invalid citations',
                     'Emitted citation numbers'),
                    ((pass_label(item), *citation_cells(row), row['invalid_citations'], row['citation_occurrences'])
                     for item in data['passes'].values() for row in (item['overall'],))), '',
             '## Scores by question type', '',
             *table(('Context', 'Type', 'Questions', *METRICS.values(), 'Complete', 'Format compliant', 'Abstention',
                     'Citations / q', 'Citation precision', 'Invalid citation rate'),
                    ((pass_label(item), kind.removesuffix('_query'), row['n'], *answer_cells(row), percent(row['complete']),
                      percent(row['format_compliant']), percent(row['abstention']), *citation_cells(row))
                     for item in data['passes'].values() for kind, row in item['by_question_type'].items())), '',
             '## Scores by whether the context was complete', '',
             *table(('Context', 'Evidence coverage', 'Questions', 'EM', 'Grounded EM'),
                    ((pass_label(item), state, row['n'], percent(row['em']), percent(row['grounded_em']))
                     for item in data['passes'].values() for state, row in item.get('by_context_coverage', {}).items())), '',
             '## Paired comparisons', '',
             'Differences subtract the second row from the first. The estimates and 95% percentile intervals are in '
             'percentage points. Seed 13 drew 10,000 paired question resamples within each outer fold, keeping the '
             'number of sampled questions per fold fixed.', '',
             *table(('Comparison', *METRICS.values()),
                    ((row['label'], *(interval(row['metrics'][key]) for key in METRICS)) for row in data['paired'])), '',
             'These are the widths, in percentage points, of the intervals for the main FINAL versus rules comparison.', '',
             *table(('Comparison', *METRICS.values()),
                    ((row['label'], *(number(row['metrics'][key]['width_pp']) for key in METRICS))
                     for row in data['paired'] if row['left'].startswith('final_') and row['right'].startswith('rules_'))), '',
             '## Reader cost', '',
             'Seconds per question average the measured batch time per question, using the original timing for '
             'any answer reused from an identical formatted prompt. GPU hours count measured generation batches '
             'once, including pilot batches that contributed cached answers. They exclude model loading and CPU '
             'retrieval audits.', '',
             *table(('Context', 'Seconds / q', 'GPU hours', 'Generated', 'Reused', 'Mean input tokens',
                     'Mean new tokens', 'Hit generation limit'),
                    ((pass_label(item), number(row['seconds_per_question'], 4), number(row['generation_gpu_hours'], 4),
                      row['generated_questions'], row['reused_questions'], number(row['input_tokens'], 1),
                      number(row['generated_tokens'], 1), row['finish_reasons'].get('length', 0))
                     for item in data['passes'].values() for row in (item['overall'],))), '',
             f"Total recorded reader generation time was **{data['timing']['total_generation_gpu_hours']:.4f} GPU hours**. "
             f"Model loading took {data['timing']['model_load_seconds']:.1f} seconds of wall time.", '',
             '[Run metadata](run_metadata.json) · [Aggregate metrics](reader_metrics.json) · '
             '[Per-question scores](per_question.json) · [Raw generations](generations/)', '']
    return '\n'.join(lines)


def main():
    metrics, scores = build_metrics(OUT / 'contexts.json', OUT / 'sample_ids.json', OUT / 'run_metadata.json')
    artifacts = {OUT / 'reader_metrics.json': json.dumps(metrics, ensure_ascii=False, indent=2),
                 OUT / 'per_question.json': json.dumps(scores, ensure_ascii=False, indent=2),
                 OUT / 'READER_REPORT.md': render_report(metrics)}
    for path, content in artifacts.items():
        if path.exists() and path.read_text(encoding='utf-8') != content:
            raise FileExistsError(f'Keep any completed report artifact intact at {path}')
    for path, content in artifacts.items():
        if not path.exists():
            pending = path.with_suffix(f'{path.suffix}.tmp')
            pending.write_text(content, encoding='utf-8')
            pending.rename(path)
    print(f'Saved reader report to {OUT / "READER_REPORT.md"}', flush=True)


if __name__ == '__main__':
    main()
