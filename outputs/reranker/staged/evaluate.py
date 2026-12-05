"""Evaluate a completed stage's frozen candidates without regenerating splits."""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from itertools import chain
import math
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from stage0_builder import CAP, CV, OUT, SYSTEMS, select
from common.data import load_chunks, load_json, load_queries
from hybrid_claims.llm_generate import write_json
from hybrid_claims.reranker_step1 import MAX_LENGTH, MODEL, REVISION
from hybrid_claims.split_training_cv_metrics import gold_articles, validate_folds


FOLDS = ('fold_1', 'fold_2')
CUTS = (10, 6)


@dataclass(frozen=True)
class Unit:
    system: str
    mode: str
    reranker: str
    fold: str | None = None

    @property
    def filename(self):
        parts = (self.reranker, self.system, self.mode)
        return '_'.join((*parts, self.fold) if self.fold else parts) + '.json'


def plan_stage(stage):
    if stage == 2:
        return [Unit(system, mode, 'base') for system in SYSTEMS for mode in ('B', 'C')]
    if stage == 3:
        return [Unit(system, 'A', 'none') for system in SYSTEMS]
    if stage == 4:
        units = []
        for fold in FOLDS:
            for reranker in ('dpo', 'bt'):
                units.extend(Unit(system, mode, reranker, fold) for system in ('rules', 'few_dpo')
                             for mode in ('B', 'C'))
            units.append(Unit('few_base', 'C', 'dpo', fold))
        return units
    raise ValueError(f'Unsupported evaluation stage {stage}')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def require_previous_report(stage):
    path = OUT / f'STAGE{stage - 1}_REPORT.md'
    text = path.read_text(encoding='utf-8').strip() if path.is_file() else ''
    heading, _, body = text.partition('\n')
    if not heading.startswith(f'# Stage {stage - 1} ') or not body.strip():
        raise RuntimeError(f'Complete and write {path.name} before running Stage {stage}')
    return {'name': path.name, 'sha256': digest(path)}


def matched_inputs():
    manifest_path = CV / 'folds.json'
    manifest = load_json(manifest_path)
    queries, chunks = load_queries(), load_chunks()
    folds = validate_folds(manifest, gold_articles(queries))
    qids = manifest['eligible_qids']
    if len(qids) != 2251 or qids != sorted(folds['fold_1']['test'] + folds['fold_2']['test']):
        raise ValueError('Unexpected eligible questions in the matched evaluation')

    check = load_json(OUT / 'stage0_checks.json')
    topup = load_json(OUT / 'stage0_topup_checks.json')
    folds_hash = digest(manifest_path)
    if (check['status'] != 'pass' or check['folds_sha256'] != folds_hash
            or topup['contexts_checked'] != len(qids) * len(SYSTEMS) * len(CUTS)):
        raise ValueError('Stage 0 checks did not pass for this fold manifest')

    path = OUT / 'stage0_matched_candidates.json'
    rows = load_json(path)['rows']
    if [row['qid'] for row in rows] != qids:
        raise ValueError('Stage 0 candidates do not exactly match the eligible test questions')
    for row in rows:
        qid = row['qid']
        if set(row['systems']) != set(SYSTEMS):
            raise ValueError(f'Stage 0 has the wrong splitters for qid {qid}')
        control = row['systems']['rules']
        if control['texts'][0] != queries[qid]['query'] or not 100 <= len(control['lists'][0]) <= 200:
            raise ValueError(f'Unexpected whole-question list for qid {qid}')
        for bundle in row['systems'].values():
            if (bundle['qid'] != qid or bundle['texts'][0] != control['texts'][0]
                    or bundle['lists'][0] != control['lists'][0] or bundle['backfill'] != control['backfill']
                    or len(bundle['lists']) != len(bundle['texts'])
                    or any(len(ids) != 60 for ids in bundle['lists'][1:])):
                raise ValueError(f'Stage 0 candidate geometry changed for qid {qid}')
            if any(len(ids) != len(set(ids)) or any(type(cid) is not int or not 0 <= cid < len(chunks) for cid in ids)
                   for ids in [*bundle['lists'], bundle['backfill']]):
                raise ValueError(f'Stage 0 contains invalid candidate IDs for qid {qid}')
    return ({row['qid']: row['systems'] for row in rows}, queries, chunks, folds,
            {'candidate_sha256': digest(path), 'folds_sha256': folds_hash})


def selected_checkpoints(folds):
    from stage1_select import choose_checkpoints, fingerprint

    checkpoints = {}
    for fold in FOLDS:
        path = OUT / fold / 'selection.json'
        selection = load_json(path)
        heldout = folds[fold]['heldout']
        if selection['fold'] != fold or selection['question_ids'] != heldout:
            raise ValueError(f'Selection for {fold} did not use its saved held-out questions')
        choices = choose_checkpoints(selection['trials'])
        for objective in ('dpo', 'bt'):
            key = 'selected_' + objective
            selected = selection[key]
            if (selected != choices[key] or selected['fold'] != fold or selected['question_ids'] != heldout
                    or set(heldout) & set(folds[fold]['test'])):
                raise ValueError(f'Invalid held-out selection for {fold}/{objective}')
            checkpoint = (OUT / selected['adapter']).resolve()
            if (not checkpoint.is_relative_to(OUT / fold)
                    or selected['adapter_sha256'] != fingerprint(checkpoint)):
                raise ValueError(f'Unexpected selected adapter contents for {fold}/{objective}')
            checkpoints[fold, objective] = {'path': checkpoint, 'metadata': {
                'adapter': selected['adapter'], 'adapter_sha256': selected['adapter_sha256'],
                'adapter_epoch': selected['epoch'], 'adapter_beta': selected['beta'],
                'selection_sha256': digest(path),
            }}
    return checkpoints


def bundle_pairs(bundle, mode):
    if mode == 'A':
        return {}
    if mode == 'B':
        return dict.fromkeys((bundle['texts'][0], cid) for cid in chain.from_iterable(bundle['lists']))
    if mode == 'C':
        return dict.fromkeys((text, cid) for text, ids in zip(bundle['texts'], bundle['lists'], strict=True)
                             for cid in ids)
    raise ValueError(f'Unknown evaluation mode {mode}')


def selection_result(bundle, mode, budget, picker, chunks, logits, capacity):
    topup = budget == 'topup'
    start = perf_counter()
    ids, filled = select(picker, bundle, mode, topup, logits=logits, k=CUTS[0])
    seconds = perf_counter() - start
    expected = CUTS[0] if topup else min(CUTS[0], capacity)
    expected_fill = max(0, CUTS[0] - capacity) if topup else 0
    if (len(ids) != expected or filled != expected_fill or len(set(ids)) != expected
            or not all(type(cid) is int and 0 <= cid < len(chunks) for cid in ids)
            or any(n > CAP for n in Counter(chunks[cid]['article_id'] for cid in ids).values())):
        raise ValueError(f'Invalid {mode} {budget} context for qid {bundle["qid"]}')
    boundary = len(ids) - filled
    union = set(chain.from_iterable(bundle['lists']))
    if not set(ids[:boundary]) <= union or not set(ids[boundary:]) <= set(bundle['backfill']):
        raise ValueError(f'Context includes a chunk outside its frozen candidate sources for qid {bundle["qid"]}')
    short_prefix = ids[:CUTS[1]]
    return {'ids@10': ids, 'ids@6': short_prefix, 'topup@10': filled,
            'topup@6': max(0, len(short_prefix) - boundary), 'selection_seconds': seconds}


def evaluate_rows(bundles, queries, chunks, mode, budgets, scores):
    if any(not math.isfinite(value) or not math.isfinite(seconds) or seconds < 0
           for value, seconds in scores.values()):
        raise ValueError('Invalid cross-encoder logits or timing measurements')
    logits = {pair: record[0] for pair, record in scores.items()}
    picker = SimpleNamespace(retrieval=SimpleNamespace(chunks=chunks))
    rows = []
    for bundle in bundles:
        qid = bundle['qid']
        pairs = bundle_pairs(bundle, mode)
        split_time, candidate_time = (bundle[key] for key in ('split_seconds', 'candidate_seconds'))
        if any(not math.isfinite(value) or value < 0 for value in (split_time, candidate_time)):
            raise ValueError(f'Invalid generation or candidate timing for qid {qid}')
        rerank_time = math.fsum(scores[pair][1] for pair in pairs)
        unique_chunks = set(chain.from_iterable(bundle['lists']))
        capacity = sum(min(CAP, n) for n in Counter(chunks[cid]['article_id'] for cid in unique_chunks).values())
        contexts = {}
        for budget in budgets:
            context = selection_result(bundle, mode, budget, picker, chunks, logits, capacity)
            elapsed = candidate_time + rerank_time + context['selection_seconds']
            contexts[budget] = {**context, 'seconds': elapsed, 'seconds_with_split': elapsed + split_time}
        if 'topup' in contexts and 'no_topup' in contexts:
            primary, secondary = (contexts[name]['ids@10'] for name in ('topup', 'no_topup'))
            if primary[:len(secondary)] != secondary:
                raise ValueError(f'Top-up changed the unfilled ranking for qid {qid}')
        rows.append({'qid': qid, 'question_type': queries[qid]['question_type'], 'split_seconds': split_time,
                     'candidate_seconds': candidate_time, 'reranker_seconds': rerank_time,
                     'pairs': len(pairs), 'fallback': bundle['fallback'], 'budgets': contexts})
    return rows


def evaluate_unit(unit, stage, state, prior, checkpoints, batch_size):
    candidates, queries, chunks, folds, fingerprints = state
    qids = sorted(folds[unit.fold]['test']) if unit.fold else sorted(candidates)
    bundles = [candidates[qid][unit.system] for qid in qids]
    ckpt = checkpoints[unit.fold, unit.reranker] if unit.fold else {'path': None, 'metadata': {}}
    budgets = ['topup'] if stage == 4 else ['topup', 'no_topup']
    scoring_model = (None if unit.mode == 'A' else
                     {'name': MODEL, 'revision': REVISION, 'dtype': 'float16', 'max_length': MAX_LENGTH})
    design = {'schema': 1, 'stage': stage, 'system': unit.system, 'mode': unit.mode,
              'reranker': unit.reranker, 'fold': unit.fold, 'budgets': budgets, 'question_ids': qids,
              'preceding_report': prior, 'cap': CAP, 'cutoffs': list(CUTS), 'scoring_model': scoring_model,
              **fingerprints, **ckpt['metadata']}
    path = OUT / f'stage{stage}_rankings' / unit.filename
    if path.is_file():
        saved = load_json(path)
        if saved['design'] != design or [row['qid'] for row in saved['rows']] != qids:
            raise ValueError(f'Existing ranking unit does not match its frozen inputs at {path}')
        print(f'Keeping completed {path.name}', flush=True)
        return

    print(f'Stage {stage} {unit.reranker} {unit.system} {unit.mode} {unit.fold or "all folds"}', flush=True)
    pairs = dict.fromkeys(pair for bundle in bundles for pair in bundle_pairs(bundle, unit.mode))
    if pairs:
        from stage_logits import score_pairs

        scores, runtime = score_pairs(pairs, chunks, checkpoint=ckpt['path'], batch_size=batch_size)
        if scores.keys() != pairs.keys() or runtime['requested_pairs'] != len(pairs):
            raise ValueError('Scoring returned different query–chunk pairs from its frozen unit')
    else:
        scores = {}
        runtime = {'requested_pairs': 0, 'archived_pairs': 0, 'staged_pairs': 0, 'new_pairs': 0,
                   'new_scoring_wall_seconds': 0.0, 'gpu_job_wall_seconds': 0.0, 'cache': None}
    rows = evaluate_rows(bundles, queries, chunks, unit.mode, budgets, scores)
    if path.exists():
        raise FileExistsError(f'Another process already saved {path}')
    write_json(path, {'design': design, 'runtime': runtime, 'rows': rows})
    print(f'Saved {path.name} with {len(rows):,} ranked questions', flush=True)


def run_stage(stage, batch_size):
    units = plan_stage(stage)
    prior = require_previous_report(stage)
    state = matched_inputs()
    checkpoints = selected_checkpoints(state[3]) if stage == 4 else {}
    for unit in units:
        evaluate_unit(unit, stage, state, prior, checkpoints, batch_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, type=int, choices=(2, 3, 4))
    parser.add_argument('--batch-size', type=int, default=192)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    run_stage(args.stage, args.batch_size)


if __name__ == '__main__':
    main()
