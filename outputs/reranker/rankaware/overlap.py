"""Audit Stage 4 gains by fold-local training-positive chunk exposure."""

import math
from pathlib import Path
import runpy
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
STAGED = OUT.parent / 'staged'
ROOT = OUT.parents[2]
sys.path[:0] = [str(STAGED), str(ROOT)]

import stage_reports as staged
from common.data import gold_facts, load_chunks, load_json, load_queries
from common.metrics import _norm
from hybrid_claims.llm_generate import write_json
from hybrid_claims.split_training_cv_metrics import gold_articles, validate_folds


METRICS = staged.METRICS
FOLDS = ('fold_1', 'fold_2')
STRATA = {'no_overlap': 'No gold chunk was a training positive',
          'overlap': 'At least one gold chunk was a training positive'}


def fold_exposure(manifest, queries, chunks):
    folds = validate_folds(manifest, gold_articles(queries))
    membership, provenance = {}, {}
    for fold in FOLDS:
        part = folds[fold]
        path = STAGED / fold / 'groups.json'
        source = load_json(path)
        training = set(part['train'])
        if source['fold'] != fold or set(source['train_qids']) != training:
            raise ValueError(f'Group archive does not match the fixed training pool for {fold}')
        rows = source['groups']
        used = {group['qid'] for group in rows}
        positive_ids = sorted({group['positive'] for group in rows})
        if (not used or not used <= training or used & set(part['heldout'] + part['test'])
                or not all(type(cid) is int and 0 <= cid < len(chunks) for cid in positive_ids)):
            raise ValueError(f'Invalid training-positive archive for {fold}')
        positive_texts = [_norm(chunks[cid]['text']) for cid in positive_ids]
        for qid in part['test']:
            if qid in membership:
                raise ValueError(f'Question {qid} appears in both outer test folds')
            facts = [_norm(fact) for fact in gold_facts(queries[qid])]
            if not facts or not all(facts):
                raise ValueError(f'Question {qid} has no valid gold facts')
            overlap = any(any(fact in text for fact in facts) for text in positive_texts)
            membership[qid] = 'overlap' if overlap else 'no_overlap'
        provenance[fold] = {'groups': len(rows), 'training_questions_with_groups': len(used),
                            'unique_positive_chunks': len(positive_ids), 'positive_chunk_ids': positive_ids,
                            'source_sha256': staged.sha(path)}
    if sorted(membership) != manifest['eligible_qids']:
        raise ValueError('Exposure labels do not match the pooled outer test questions')
    return membership, provenance


def comparisons():
    condition = staged.condition
    rerankers = ('base', 'dpo', 'bt')
    pairs = [(condition(tuned, system, mode), condition('base', system, mode))
             for tuned in rerankers[1:] for system in ('rules', 'few_dpo') for mode in ('B', 'C')]
    pairs.append((condition('dpo', 'few_base', 'C'), condition('base', 'few_base', 'C')))
    pairs.extend((condition(rank, 'few_dpo', mode), condition(rank, 'rules', mode))
                 for rank in rerankers for mode in ('B', 'C'))
    return pairs


def audited_records(cohorts, manifest, queries, chunks):
    qids = cohorts['cv_eligible']
    folds = manifest['folds']
    evaluate = runpy.run_path(str(staged.UPSTREAM))['calculate_metrics']
    observed, hashes = {}, {}
    for stage in (2, 4):
        scores, _ = staged.read_rankings(stage, qids, folds, queries, chunks, evaluate, STAGED)
        metrics_path = staged.metrics_path(stage, STAGED)
        original = load_json(metrics_path)
        for name, records in scores.items():
            if not name.endswith('/topup'):
                continue
            recomputed = np.array([records[qid]['metrics'] for qid in qids])
            if not np.array_equal(recomputed, np.array(original['question_scores'][name])):
                raise ValueError(f'Rescored Stage {stage} does not match the recorded question metrics for {name}')
            observed[name] = recomputed
        hashes[f'stage{stage}_metrics.json'] = staged.sha(metrics_path)
    return observed, hashes


def cohort_tables(qids, eligible, folds, membership, scores, comparisons):
    needed = sorted({name for pair in comparisons for name in pair}, key=staged.system_order)
    results = {}
    for name in STRATA:
        ids = [qid for qid in qids if membership[qid] == name]
        positions = staged.stratum_indexes(eligible, ids, folds)
        group_counts = {fold: len(index) for fold, index in positions.items()}
        merged = [i for fold in FOLDS for i in positions[fold]]
        summary = {'n': len(ids), 'qids': ids, 'fold_counts': group_counts, 'system_means': {}, 'paired95': {}}
        if ids:
            summary['system_means'] = {system: dict(zip(METRICS, scores[system][merged].mean(axis=0).tolist(), strict=True))
                                       for system in needed}
            for left, right in comparisons:
                ci = staged.paired(scores[left], scores[right], positions)
                if any(not math.isclose(values[0], summary['system_means'][left][metric]
                                         - summary['system_means'][right][metric], abs_tol=1e-12)
                       for metric, values in ci.items()):
                    raise ValueError('Paired difference disagrees with the stratum means')
                summary['paired95'][staged.comparison_key(left, right)] = {'left': left, 'right': right, 'metrics': ci}
        results[name] = summary
    if sum(row['n'] for row in results.values()) != len(qids):
        raise ValueError('Overlap strata do not partition the evaluation cohort')
    return results


def render_report(data):
    rule, few = (staged.condition('dpo', system, 'C') for system in ('rules', 'few_dpo'))
    outcome = []
    for label, splits in data['cohorts'].items():
        parts = []
        key = staged.comparison_key(few, rule)
        for name, row in splits.items():
            if row['n']:
                delta = staged.interval_cell(row['paired95'][key]['metrics']['complete@10'])
                exposure = 'with overlap' if name == 'overlap' else 'without overlap'
                parts.append(f'{delta} {exposure}')
        outcome.append(f"{staged.SPLIT_NAMES[label]} gave {', '.join(parts)}.")
    lines = ['# Step 0 Training-positive chunk overlap', '',
             'With DPO reranker C, the complete@10 difference between few-shot DPO and rules is reported '
             'in percentage points with paired 95% intervals. ' + ' '.join(outcome), '',
             '## Definition and counts', '',
             'For each outer fold, the positive set contains the distinct chunk IDs recorded as `positive` '
             'in its reranker training groups. A held-out test question has overlap if any chunk in that '
             'set contains any of its full gold facts after removing spaces and line breaks, the benchmark’s '
             'support rule. This test uses the adapter’s own training fold. The two strata reflect exact '
             'chunk exposure. Questions can still share an article without sharing a positive chunk.', '',
             '| Fold | Training groups | Training questions with groups | Distinct positive chunks |',
             '|---|---:|---:|---:|']
    for fold, row in data['training_positives'].items():
        lines.append(f"| {fold} | {row['groups']:,} | {row['training_questions_with_groups']:,} | "
                     f"{row['unique_positive_chunks']:,} |")
    lines += ['', '| Cohort | Exposure | Fold 1 | Fold 2 | Questions |', '|---|---|---:|---:|---:|']
    for cohort, rows in data['cohorts'].items():
        for name, row in rows.items():
            lines.append(f"| {staged.SPLIT_NAMES[cohort]} | {STRATA[name]} | {row['fold_counts']['fold_1']:,} | "
                         f"{row['fold_counts']['fold_2']:,} | {row['n']:,} |")
    lines += ['', 'All metrics were independently recounted from the saved Stage 2 and Stage 4 ranked chunks. '
              'The matched conditions use top-up, cap two per article and a six-chunk prefix. The 95% intervals '
              'use 10,000 paired bootstrap draws with seed 13, resampling within each outer fold and exposure '
              'stratum. Intervals describe variation across questions for the fitted models. The stratum '
              'comparisons are descriptive.', '']
    for cohort, rows in data['cohorts'].items():
        lines += [f'## {staged.SPLIT_NAMES[cohort]}', '']
        for name, row in rows.items():
            lines += [f"### {STRATA[name]} ({row['n']:,})", '']
            if not row['n']:
                continue
            columns = ' | '.join(METRICS)
            divider = '|---|' + '---:|' * len(METRICS)
            lines += [f'| System | {columns} |', divider]
            for system, stats in row['system_means'].items():
                values = ' | '.join(f'{stats[metric]:.4f}' for metric in METRICS)
                lines.append(f'| {staged.label(system)} | {values} |')
            lines += ['', f'| Paired comparison | {columns} |', divider]
            for comparison in row['paired95'].values():
                values = ' | '.join(staged.interval_cell(comparison['metrics'][metric]) for metric in METRICS)
                lines.append(f"| {staged.label(comparison['left'])} vs {staged.label(comparison['right'])} | {values} |")
            lines.append('')
    lines += ['[Fold 1 training groups](../staged/fold_1/groups.json) · [Fold 2 training groups](../staged/fold_2/groups.json)',
              '', '[Base report](../staged/STAGE2_REPORT.md) · [Tuned report](../staged/STAGE4_REPORT.md) · '
              '[Exact strata, hashes and scores](step0_overlap.json) · [Reproduction script](overlap.py)', '']
    return '\n'.join(lines)


def main():
    queries, chunks = load_queries(), load_chunks()
    manifest = load_json(staged.CV / 'folds.json')
    cohorts = staged.evaluation_sets(queries, manifest)
    membership, provenance = fold_exposure(manifest, queries, chunks)
    scores, hashes = audited_records(cohorts, manifest, queries, chunks)
    pairs = comparisons()
    data = {'training_positives': provenance, 'metrics': list(METRICS), 'partitions': list(FOLDS),
            'bootstrap': {'draws': 10000, 'seed': 13, 'strata': 'outer CV fold within exposure stratum'},
            'rank_source_hashes': hashes, 'cohorts': {
                name: cohort_tables(ids, cohorts['cv_eligible'], manifest['folds'], membership, scores, pairs)
                for name, ids in cohorts.items()}}
    result = OUT / 'step0_overlap.json'
    if result.exists():
        if load_json(result) != data:
            raise ValueError(f'Existing overlap data differs at {result}')
    else:
        write_json(result, data)
    path = OUT / 'STEP0_OVERLAP.md'
    staged.publish_once(path, render_report(data))
    print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
