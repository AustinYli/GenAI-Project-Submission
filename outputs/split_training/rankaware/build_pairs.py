"""Verify archived rewards and build rank-aware preferences from the frozen draws."""

from collections import Counter
from hashlib import file_digest, sha256
import json
from math import fsum, isclose
import random
from time import perf_counter

from rankaware_retrieval import OUT, ROOT, matched_lists, extend_backfill
from common.data import gold_facts, load_json, load_queries
from common.metrics import _norm
from hybrid_claims.split_training_dpo import CV_PRECISIONS, verified_cv_fold
from hybrid_claims.split_training_generation import DESIGN, demo_messages, user_turn, write_json
from hybrid_claims.split_training_preferences import TEMPERATURE, TOP_P
from stage0_builder import CAP, CV, select
from stage1_select import save_markdown_once, save_once


FOLDS = ('fold_1', 'fold_2')
PROMPTS = ('zero', 'few')
SEED = 13
K = 20
MIN_GAP = 0.10
NEAR_BEST = 0.05
SHORT_THRESHOLD = 0.60
EPS = 1e-12
AUDIT_N = 200
OVERLAP_REPORT = ROOT / 'outputs/reranker/rankaware/STEP0_OVERLAP.md'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def first_positions(texts, facts):
    return [next((rank for rank, text in enumerate(texts, 1) if fact in text), None) for fact in facts]


def rank_reward(positions):
    if not positions:
        raise ValueError('Rank reward requires at least one gold fact')
    return fsum(1 / rank for rank in positions if rank is not None) / len(positions)


def choose_indices(records, rng, *, balance=False):
    rewards = [row['reward'] for row in records]
    highest, lowest = max(rewards), min(rewards)
    if highest - lowest + EPS < MIN_GAP:
        return None
    rejected = rng.choice([i for i, value in enumerate(rewards) if isclose(value, lowest, abs_tol=EPS, rel_tol=0)])
    if balance:
        within = [i for i, value in enumerate(rewards) if highest - value <= NEAR_BEST + EPS]
        counts = [len(row['subquestions']) for row in records]
        distance = min(abs(counts[i] - counts[rejected]) for i in within)
        choices = [i for i in within if abs(counts[i] - counts[rejected]) == distance]
    else:
        choices = [i for i, value in enumerate(rewards) if isclose(value, highest, abs_tol=EPS, rel_tol=0)]
    chosen = rng.choice(choices)
    return (chosen, rejected) if rewards[chosen] - lowest + EPS >= MIN_GAP else None


def validated_archive(fold, prompt, train, queries):
    path = CV / fold / f'3b_{prompt}'
    sample_path, score_path = path / 'samples8.json', path / 'scores8.json'
    samples, scores = load_json(sample_path), load_json(score_path)
    sample_hash = digest(sample_path)
    examples = demo_messages() if prompt == 'few' else []
    expected = {'model': '3b', 'prompt': prompt, 'examples': examples,
                'instruction': DESIGN['decomp']['prompt'],
                'qids': sorted(train, key=lambda q: (len(queries[q]['query']), q)),
                'n': 8, 'temperature': TEMPERATURE, 'top_p': TOP_P,
                'max_new_tokens': DESIGN['decomp']['max_new_tokens'], 'adapter': None,
                'base_precision': CV_PRECISIONS[prompt]}
    key = sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    if (samples['settings'] != expected or samples['key'] != key or scores['samples_sha256'] != sample_hash
            or set(samples['rows']) != set(map(str, train)) or set(scores['scores']) != set(map(str, train))):
        raise ValueError(f'Archive does not match frozen draws for {fold}/{prompt}')
    raw = {qid: samples['rows'][str(qid)]['texts'] for qid in train}
    refs = {qid: scores['scores'][str(qid)] for qid in train}
    for qid in train:
        if (len(raw[qid]) != 8 or len(refs[qid]) != 8 or not all(isinstance(text, str) for text in raw[qid])
                or any(row['qid'] != qid for row in refs[qid])):
            raise ValueError(f'Wrong archive draws for {fold}/{prompt}, question {qid}')
    old_path = path / 'pairs.json'
    old = load_json(old_path)
    if old['samples_sha256'] != sample_hash or any(pair['qid'] not in train for pair in old['pairs']):
        raise ValueError(f'Old pair archive does not match draws for {fold}/{prompt}')
    return raw, refs, examples, {'samples_sha256': sample_hash, 'old_scores_sha256': digest(score_path),
                                 'old_pairs_sha256': digest(old_path), 'old_pairs': len(old['pairs'])}


def verify_context(ids, chunks, k):
    if (len(ids) != k or len(set(ids)) != k or any(not 0 <= cid < len(chunks) for cid in ids)
            or max(Counter(chunks[cid]['article_id'] for cid in ids).values()) > CAP):
        raise ValueError(f'Reward context violates exact K={k}, uniqueness, or article cap')


def score_draws(builder, raw, refs, qids, *, audit):
    retrieval = builder.retrieval
    bundles = builder.build_many((qid, text) for qid in qids for text in raw[qid])
    if not audit:
        extend_backfill(builder, bundles, K)
    scores = {qid: [] for qid in qids}
    normalized_chunks = {}
    normalized_facts = {qid: [_norm(fact) for fact in gold_facts(retrieval.queries[qid])] for qid in qids}
    for bundle in bundles:
        qid = bundle['qid']
        idx = len(scores[qid])
        baseline = refs[qid][idx]
        chunks = retrieval.chunks
        ids10, topup10 = select(builder, bundle, 'A', True, k=10)
        verify_context(ids10, chunks, 10)
        if audit:
            ids = ids10
            topup = topup10
        else:
            ids, topup = select(builder, bundle, 'A', True, k=K)
            verify_context(ids, chunks, K)
            if ids[:10] != ids10:
                raise ValueError(f'K=20 prefix differs from exact K=10 for question {qid}, draw {idx}')
        for cid in ids:
            if cid not in normalized_chunks:
                normalized_chunks[cid] = _norm(chunks[cid]['text'])
        positions = first_positions([normalized_chunks[cid] for cid in ids], normalized_facts[qid])
        n = sum(rank is not None and rank <= 10 for rank in positions)
        subqueries = bundle['texts'][1:]
        record = {'draw': idx, 'subquestions': subqueries, 'fallback': bundle['fallback'],
                  'complete@10': int(n == len(positions)), 'recall@10': n / len(positions)}
        if any(record[key] != baseline[key] for key in ('subquestions', 'fallback', 'complete@10', 'recall@10')):
            raise ValueError(f'Archived score differs for question {qid}, draw {idx}')
        if ids10 != baseline['ids@10']:
            raise ValueError(f'Archived context differs for question {qid}, draw {idx}')
        if not audit:
            record.update(reward=rank_reward(positions), positions=positions, ids20=ids,
                          topup10=topup10, topup20=topup)
        scores[qid].append(record)
    return scores


def build_preferences(qids, raw, scores, examples, queries, *, balance=False):
    rng = random.Random(SEED)
    pairs = []
    for qid in sorted(qids):
        draws = scores[qid]
        indices = choose_indices(draws, rng, balance=balance)
        if indices is None:
            continue
        chosen, rejected = indices
        pair = {'qid': qid, 'prompt': [*examples, user_turn(queries[qid]['query'])]}
        for key, i in (('chosen', chosen), ('rejected', rejected)):
            record = draws[i]
            pair.update({key: raw[qid][i], f'{key}_index': i, f'{key}_reward': record['reward'],
                         f'{key}_recall': record['recall@10'], f'{key}_complete': record['complete@10'],
                         f'{key}_subquestions': len(record['subquestions'])})
        if pair['chosen'] == pair['rejected']:
            raise ValueError(f'Identical completions received different rewards for question {qid}')
        pairs.append(pair)
    return pairs


def statistics(pairs):
    gap = fsum(pair['chosen_reward'] - pair['rejected_reward'] for pair in pairs)
    differences = [row['chosen_subquestions'] - row['rejected_subquestions'] for row in pairs]
    return {'pairs': len(pairs), 'mean_gap': gap / len(pairs) if pairs else 0,
            'shorter': sum(diff < 0 for diff in differences), 'equal': differences.count(0),
            'longer': sum(diff > 0 for diff in differences)}


def report(summary):
    lines = ['# Step 1 rank-aware preference pairs', '',
             'The archived rewards and ordered top-10 chunks matched on all eight draws from 200 '
             'training questions per fold and prompt before scoring the new reward. The same comparisons '
             'also passed across all draws while building the pairs.', '',
             'The reward is the mean reciprocal rank of each gold fact’s first matching chunk in the '
             'top 20. Missing facts contribute zero. Selection A uses the matched hybrid lists, a maximum '
             'of two chunks per article, and the existing whole-question top-up. Every top 20 begins '
             'with the original top 10. Every stored draw also records complete@10 and recall@10.', '',
             'The initial preference pairs take the highest and lowest rewards, with random choices among '
             'ties using seed 13. Each arm resets the seed. A pair needs a reward gap of at least 0.10. '
             'An arm with more than 60% shorter chosen splits uses the alternative closest-length rule. '
             'That rule draws the reject from the same seeded minimum-reward ties and selects the nearest '
             'sub-query count among draws within 0.05 of the maximum. The resulting gap still must meet 0.10.', '',
             '| Fold | Prompt | Version | Old pairs | New pairs | Mean reward gap | Shorter | Equal | Longer |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in summary['arms']:
        for version, counts in arm['versions'].items():
            label = f"{version}{' (used)' if version == arm['selected'] else ''}"
            count = counts['pairs']
            format_count = lambda key: f"{counts[key]:,} ({counts[key] / max(count, 1):.1%})"
            lines.append(f"| {arm['fold']} | {arm['prompt']} | {label} | {arm['old_pairs']} | {count} | "
                         f"{counts['mean_gap']:.4f} | {format_count('shorter')} | {format_count('equal')} | "
                         f"{format_count('longer')} |")
    lines.extend(['', f"Checked {summary['audit_draws']:,} archived draws before computing rank-aware rewards. "
                  f"Scored {summary['rankaware_draws']:,} total draws using the saved samples. "
                  f"BGE setup, embedding and dense-index calls took {summary['gpu_seconds']:.2f} seconds.", '',
                  '[Machine-readable summary](pair_build.json) · [Archive checks](archive_check.json)', ''])
    return '\n'.join(lines)


def main():
    if not OVERLAP_REPORT.is_file():
        raise FileNotFoundError('Complete the Step 0 overlap report before building preferences')
    manifest_path = CV / 'folds.json'
    manifest, queries = load_json(manifest_path), load_queries()
    design = {'folds_sha256': digest(manifest_path), 'overlap_report_sha256': digest(OVERLAP_REPORT),
              'reward': 'mean reciprocal first matching gold rank at 20', 'seed': SEED,
              'minimum_gap': MIN_GAP, 'near_best': NEAR_BEST, 'short_threshold': SHORT_THRESHOLD}
    output = OUT / 'pair_build.json'
    if output.is_file():
        summary = load_json(output)
        if summary['design'] != design or any(digest(OUT / arm['path']) != arm['pairs_sha256'] for arm in summary['arms']):
            raise ValueError('Existing Step 1 files no longer match the frozen design')
        save_markdown_once(OUT / 'STEP1_PAIRS.md', report(summary))
        return
    started = perf_counter()
    folds = {name: verified_cv_fold(manifest, name, queries) for name in FOLDS}
    archive = {(fold, prompt): validated_archive(fold, prompt, folds[fold]['train'], queries)
               for fold in FOLDS for prompt in PROMPTS}
    rng = random.Random(SEED)
    audit_qids = {name: sorted(rng.sample(sorted(fold['train']), AUDIT_N)) for name, fold in folds.items()}
    checked = draws = 0
    arms = []
    with matched_lists() as builder:
        for (fold, prompt), (raw, refs, _, _) in archive.items():
            result = score_draws(builder, raw, refs, audit_qids[fold], audit=True)
            verified = sum(map(len, result.values()))
            checked += verified
            print(f'{fold} {prompt}: reproduced {verified:,} old complete@10 rewards and exact ranks', flush=True)
        save_once(OUT / 'archive_check.json', {'design': design, 'qids_per_fold': audit_qids, 'draws_matched': checked})
        for (fold, prompt), (raw, refs, examples, provenance) in archive.items():
            qids = folds[fold]['train']
            arm = OUT / fold / f'3b_{prompt}'
            arm.mkdir(parents=True, exist_ok=True)
            ready = arm / 'reward_scores.json'
            if ready.exists():
                saved = load_json(ready)
                if (saved['design'] != design or saved['source'] != provenance
                        or set(saved['scores']) != set(map(str, qids))):
                    raise ValueError(f'Saved reward rows do not match {fold}/{prompt}')
                scores = {int(qid): rows for qid, rows in saved['scores'].items()}
            else:
                scores = score_draws(builder, raw, refs, qids, audit=False)
                save_once(ready, {'design': design, 'source': provenance, 'scores': scores})
            draws += sum(map(len, scores.values()))
            pairs = build_preferences(qids, raw, scores, examples, queries)
            counts = statistics(pairs)
            versions = {'reward extremes': counts}
            selected = 'reward extremes'
            metadata = {'fold': fold, 'model': '3b', 'prompt': prompt, 'base_precision': CV_PRECISIONS[prompt],
                        'samples_per_train_question': 8, 'train_questions': len(qids), 'design': design, **provenance}
            if counts['shorter'] > SHORT_THRESHOLD * counts['pairs']:
                save_once(arm / 'pairs_extremes.json', {**metadata, 'version': selected, 'pairs': pairs})
                pairs = build_preferences(qids, raw, scores, examples, queries, balance=True)
                selected = 'closest length'
                versions[selected] = statistics(pairs)
            path = arm / 'pairs.json'
            save_once(path, {**metadata, 'version': selected, 'pairs': pairs})
            arms.append({'fold': fold, 'prompt': prompt, 'old_pairs': provenance['old_pairs'],
                         'versions': versions, 'selected': selected, 'path': path.relative_to(OUT).as_posix(),
                         'pairs_sha256': digest(path)})
            print(f'{fold} {prompt}: {len(pairs):,} selected pairs ({selected})', flush=True)
        gpu_seconds = builder.retrieval.gpu_seconds
    summary = {'design': design, 'audit_draws': checked, 'rankaware_draws': draws, 'arms': arms,
               'gpu_seconds': gpu_seconds, 'wall_seconds': perf_counter() - started}
    save_once(output, summary)
    save_markdown_once(OUT / 'STEP1_PAIRS.md', report(summary))


if __name__ == '__main__':
    main()
