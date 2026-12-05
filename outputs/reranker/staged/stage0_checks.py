"""Check matched candidate construction and old-ranking regression without CUDA inference."""

from collections import Counter
from contextlib import closing, nullcontext
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from common.data import gold_facts, load_queries
from common.metrics import facts_found
from hybrid_claims.reranker_dpo_c_candidates import ARMS, cv_sources, raw_decompositions
from hybrid_claims.split_training_cv_metrics import gold_articles, validate_folds
from hybrid_claims.split_training_dpo import CV_PRECISIONS
from hybrid_claims.split_training_generation import read_json, write_json
from hybrid_claims.split_training_preferences import TEMPERATURE, TOP_P
from stage0_builder import StageLists, select


STAGED = Path(__file__).resolve().parent
RERANKER = STAGED.parent
CV = RERANKER.parent / 'split_training' / 'cv'
CHECKS = STAGED / 'stage0_checks.json'
FOLDS = ('fold_1', 'fold_2')
CUTS = (10, 6)
SAMPLE_SEED = 13
SAMPLE_PER_FOLD = 200
DRAWS = 8


def file_hash(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def archive_index(rows, qids, name):
    indexed = {row['qid']: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != set(qids):
        raise ValueError(f'{name} does not cover the eligible question IDs exactly once')
    return indexed


def open_logits(filename, prefix):
    if Path(filename).name != filename or not filename.startswith(prefix):
        raise ValueError(f'Unexpected {prefix} logit archive path')
    path = (RERANKER / filename).resolve()
    return sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)


def archived_scores(conn, bundles, score_union=False):
    needed = {}
    for bundle in bundles:
        for text, ids in zip(bundle['texts'], bundle['lists'], strict=True):
            needed.setdefault(text, set()).update(ids)
        if score_union:
            needed[bundle['texts'][0]].update(cid for ids in bundle['lists'] for cid in ids)
    values = list(needed)
    markers = ','.join('?' for _ in values)
    scored = {(text, cid): logit for text, cid, logit in conn.execute(
        f'SELECT query, chunk_id, logit FROM logits WHERE query IN ({markers})', values,
    ) if cid in needed[text]}
    if len(scored) != sum(map(len, needed.values())) or any(not math.isfinite(val) for val in scored.values()):
        raise ValueError(f'Missing or invalid archived logits for qid {bundles[0]["qid"]}')
    return scored


def compare_pool(current, archived):
    if current['texts'] != archived['texts'] or current['lists'] != archived['lists']:
        raise ValueError(f'Old-config lists changed for question {current["qid"]}')
    if 'fallback' in archived and current['fallback'] != archived['fallback']:
        raise ValueError(f'Old-config fallback flag changed for question {current["qid"]}')


def compare_selection(builder, bundle, mode, logits, archive):
    for k in CUTS:
        ids, topups = select(builder, bundle, mode, False, logits=logits, k=k)
        if topups or ids != archive[f'ids@{k}']:
            raise ValueError(f'Old-config selection differs for question {bundle["qid"]}, mode {mode}, K={k}')


def check_regression(builder, folds, qids):
    step1 = read_json(RERANKER / 'step1_rankings.json')
    dpo = read_json(RERANKER / 'dpo_c_rankings.json')
    r_expected = archive_index(step1['rows'], qids, 'Old rule rankings')
    d_expected = archive_index(dpo['rows'], qids, 'Old DPO rankings')
    rule_lists = archive_index(read_json(RERANKER / 'step1_candidates.json')['rows'], qids, 'Old rule lists')
    dpo_lists = archive_index(read_json(RERANKER / 'dpo_c_candidates.json')['rows'], qids, 'Old DPO lists')
    decompositions = raw_decompositions(folds, cv_sources())

    controls = builder.build_many([(q, None) for q in qids], hybrid=False, crop_whole=True)
    with closing(open_logits(step1['runtime']['logit_cache'], 'step1_logits_')) as db:
        for q, bundle in zip(qids, controls, strict=True):
            if bundle['qid'] != q or bundle['fallback']:
                raise ValueError(f'Old-config rule builder reordered or mislabeled question {q}')
            compare_pool(bundle, rule_lists[q])
            logits = archived_scores(db, [bundle], score_union=True)
            for mode in ('A', 'B', 'C'):
                compare_selection(builder, bundle, mode, logits, r_expected[q]['systems'][mode])
    print(f'Stage 0 regression matched {len(qids):,} rule questions for A, B and C at both cutoffs', flush=True)

    calls = [(q, decompositions[arm][q][0]) for q in qids for arm in ARMS]
    variants = iter(builder.build_many(calls, hybrid=False, crop_whole=True))
    with closing(open_logits(dpo['runtime']['logit_cache'], 'dpo_c_logits_')) as db:
        for q in qids:
            bundles = [next(variants) for _ in ARMS]
            logits = archived_scores(db, bundles)
            for arm, bundle in zip(ARMS, bundles, strict=True):
                if bundle['qid'] != q:
                    raise ValueError(f'Old-config DPO builder reordered question {q}')
                compare_pool(bundle, dpo_lists[q]['systems'][arm])
                compare_selection(builder, bundle, 'C', logits, d_expected[q]['systems'][arm])
    if next(variants, None) is not None:
        raise ValueError('Old-config builder returned extra decomposition lists')
    print(f'Stage 0 regression matched {len(qids):,} DPO questions in all four arms at both cutoffs', flush=True)
    return {'status': 'pass', 'questions': len(qids), 'cutoffs': list(CUTS),
            'rule_modes': ['A', 'B', 'C'], 'dpo_c_arms': list(ARMS),
            'rule_rankings_matched': len(qids) * 3 * len(CUTS),
            'dpo_rankings_matched': len(qids) * len(ARMS) * len(CUTS)}


def reward_rows(fold, partition, prompt, chosen):
    source = CV / fold / f'3b_{prompt}'
    raw_path = source / 'samples8.json'
    samples = read_json(raw_path)
    scored = read_json(source / 'scores8.json')
    settings = samples['settings']
    train = set(partition['train'])
    if (set(settings['qids']) != train or set(map(int, samples['rows'])) != train
            or set(map(int, scored['scores'])) != train or not set(chosen) <= train
            or train & set(partition['heldout']) or train & set(partition['test'])
            or file_hash(raw_path) != scored['samples_sha256'] or settings['n'] != DRAWS
            or settings['model'] != '3b' or settings['prompt'] != prompt
            or settings['base_precision'] != CV_PRECISIONS[prompt] or settings['adapter'] is not None
            or settings['temperature'] != TEMPERATURE or settings['top_p'] != TOP_P):
        raise ValueError(f'Training samples and reward provenance do not match {fold}/{prompt}')
    entries, expected = [], []
    for q in chosen:
        texts = samples['rows'][str(q)]['texts']
        scores = scored['scores'][str(q)]
        if len(texts) != DRAWS or len(scores) != DRAWS or any(row['qid'] != q for row in scores):
            raise ValueError(f'Wrong question or draw count for {fold}/{prompt}, qid {q}')
        entries.extend((q, text) for text in texts)
        expected.extend(scores)
    return entries, expected


def check_training(builder, folds):
    rng = random.Random(SAMPLE_SEED)
    details = {}
    for fold in FOLDS:
        part = folds[fold]
        sampled = sorted(rng.sample(sorted(part['train']), SAMPLE_PER_FOLD))
        arm_counts = {}
        for prompt in CV_PRECISIONS:
            entries, expected = reward_rows(fold, part, prompt, sampled)
            bundles = builder.build_many(entries, hybrid=True, crop_whole=False)
            checked = 0
            topup_counts = Counter()
            for bundle, archived in zip(bundles, expected, strict=True):
                q = bundle['qid']
                if (q != archived['qid'] or bundle['texts'][1:] != archived['subquestions']
                        or bundle['fallback'] != archived['fallback']):
                    raise ValueError(f'Training draw changed for {fold}/{prompt}, qid {q}')
                selections = {}
                for k in CUTS:
                    ids, topups = select(builder, bundle, 'A', True, k=k)
                    chunks = builder.retrieval.chunks
                    if (len(ids) != k or len(set(ids)) != k or any(not 0 <= c < len(chunks) for c in ids)
                            or max(Counter(chunks[c]['article_id'] for c in ids).values()) > 2
                            or not 0 <= topups <= k):
                        raise ValueError(f'Training context violates exact K or article cap for qid {q}, K={k}')
                    selections[k] = ids
                    topup_counts[f'matched_topups@{k}'] += topups
                    topup_counts[f'archived_id_disagreements@{k}'] += ids != archived[f'ids@{k}']
                if selections[6] != selections[10][:6]:
                    raise ValueError(f'Training K=6 is not a K=10 prefix for {fold}/{prompt}, qid {q}')
                facts = gold_facts(builder.retrieval.queries[q])
                flags = facts_found([chunks[c]['text'] for c in selections[10]], facts, 10)
                recall = sum(flags) / len(flags)
                if recall != archived['recall@10']:
                    raise ValueError(f'Training reward differs for {fold}/{prompt}, qid {q}: '
                                     f'{recall} vs {archived["recall@10"]}')
                checked += 1
            arm_counts[prompt] = {'draws_matched': checked, **topup_counts}
            print(f'Stage 0 matched all {checked:,} training draws for {fold}/{prompt}', flush=True)
        details[fold] = {'sampled_qids': sampled, 'by_prompt': arm_counts}
    return {'status': 'pass', 'seed': SAMPLE_SEED, 'sample_per_fold': SAMPLE_PER_FOLD,
            'draws_per_question_and_prompt': DRAWS, 'folds': details,
            'total_draw_rewards_matched': sum(row['draws_matched'] for fold in details.values()
                                               for row in fold['by_prompt'].values())}


def run_checks(builder=None):
    manifest = read_json(CV / 'folds.json')
    folds = validate_folds(manifest, gold_articles(load_queries()))
    results = {'status': 'pending', 'folds_sha256': file_hash(CV / 'folds.json')}
    error = None
    try:
        with (StageLists() if builder is None else nullcontext(builder)) as active:
            results['regression'] = check_regression(active, folds, manifest['eligible_qids'])
            results['training_match'] = check_training(active, folds)
        results['status'] = 'pass'
    except (RuntimeError, ValueError, KeyError, OSError, sqlite3.Error, StopIteration) as exc:
        error = exc
        results.update(status='fail', error=f'{type(exc).__name__}: {exc}')
    if CHECKS.is_file():
        if read_json(CHECKS) != results:
            raise FileExistsError(f'Existing Stage 0 check result differs at {CHECKS}')
    else:
        write_json(CHECKS, results)
    if error is not None:
        raise RuntimeError(f'Stage 0 checks failed. See {CHECKS}') from error
    return results


if __name__ == '__main__':
    run_checks()
