"""A/B/C ablation for every splitter from saved candidates and cached reranker scores (no GPU).

A = no reranker (round-robin over the unreranked lists); B = union of all lists reranked once against the
whole question; C = each list reranked against its own query, then round-robin. Cap 2, K = 10, no top-up.
B is computed only where every (question, chunk) score is already cached; missing pairs are counted.
"""
import json
import sqlite3
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.data import gold_facts, load_chunks, load_queries, split_queries  # noqa: E402
from common.metrics import calculate_metrics, facts_found  # noqa: E402
from collections import defaultdict  # noqa: E402


def pick(lists, K, chunks, cap=None):
    """Same as hybrid_claims.run.pick (copied so this runs without scipy)."""
    picked, seen, per_art, pos = [], set(), defaultdict(int), [0] * len(lists)
    while len(picked) < K:
        prog = False
        for i, lst in enumerate(lists):
            while pos[i] < len(lst) and len(picked) < K:
                c = lst[pos[i]]
                pos[i] += 1
                a = chunks[c]["article_id"]
                if c in seen or (cap and per_art[a] >= cap):
                    continue
                picked.append(c)
                seen.add(c)
                per_art[a] += 1
                prog = True
                break
        if not prog:
            break
    return picked

R = ROOT / 'outputs/reranker'
chunks, queries = load_chunks(), load_queries()
test = set(q for q in split_queries(queries, seed=13)[1] if queries[q]['question_type'] != 'null_query')
step1 = {r['qid']: r for r in json.loads((R / 'step1_candidates.json').read_text(encoding='utf-8'))['rows']}
dpo = json.loads((R / 'dpo_c_candidates.json').read_text(encoding='utf-8'))['rows']
step1_rank = {r['qid']: r for r in json.loads((R / 'step1_rankings.json').read_text(encoding='utf-8'))['rows']}
dpo_rank = {r['qid']: r for r in json.loads((R / 'dpo_c_rankings.json').read_text(encoding='utf-8'))['rows']}

systems = {'rule': {q: r for q, r in step1.items()}}
for name in ('zero_base', 'zero_dpo', 'few_base', 'few_dpo'):
    systems[name] = {r['qid']: {**r['systems'][name], 'qid': r['qid']} for r in dpo}

whole = {r['texts'][0] for r in step1.values()}
scores = {}
for db in sorted(R.glob('*_logits_*.sqlite3')):
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    for qtext, cid, logit, sec in con.execute('SELECT query, chunk_id, logit, seconds FROM logits'):
        if qtext in whole:
            scores[(qtext, cid)] = (logit, sec)
    con.close()


def coverage(rows_ids, qids):
    c10 = c6 = r10 = 0.0
    for ids, q in zip(rows_ids, qids):
        g = gold_facts(queries[q])
        texts = [chunks[c]['text'] for c in ids]
        f10, f6 = facts_found(texts, g, 10), facts_found(texts, g, 6)
        c10 += all(f10); c6 += all(f6); r10 += sum(f10) / len(f10)
    n = len(qids)
    return {'complete@10': c10 / n, 'complete@6': c6 / n, 'recall@10': r10 / n}


out = {}
for name, rows in systems.items():
    qids = sorted(rows)
    sel = {'A': {}, 'B': {}, 'C': {}}
    sec = {'A': {}, 'B': {}, 'C': {}}
    missing_q = missing_pairs = 0
    for q in qids:
        r = rows[q]
        lists, wq = r['lists'], r['texts'][0]
        split = r.get('split_seconds') or 0.0
        cand = r['candidate_seconds']
        sel['A'][q] = pick(lists, 10, chunks, 2)
        sec['A'][q] = cand + split
        union = list(dict.fromkeys(c for ids in lists for c in ids))
        miss = [c for c in union if (wq, c) not in scores]
        if miss:
            missing_q += 1; missing_pairs += len(miss)
        else:
            ranked = sorted(union, key=lambda c: -scores[(wq, c)][0])
            sel['B'][q] = pick([ranked], 10, chunks, 2)
            sec['B'][q] = cand + split + sum(scores[(wq, c)][1] for c in union)
        if name == 'rule':
            sel['C'][q] = step1_rank[q]['systems']['C']['ids@10']; sec['C'][q] = step1_rank[q]['systems']['C']['seconds']
            assert sel['A'][q] == step1_rank[q]['systems']['A']['ids@10'], q
            if q in sel['B']:
                assert sel['B'][q] == step1_rank[q]['systems']['B']['ids@10'], q
        else:
            s = dpo_rank[q]['systems'][name]
            sel['C'][q] = s['ids@10']; sec['C'][q] = s['seconds_with_split']
    out[name] = {'missing_B_questions': missing_q, 'missing_B_pairs': missing_pairs}
    for cohort, cq in (('pooled', qids), ('test', [q for q in qids if q in test])):
        for k in 'ABC':
            if any(q not in sel[k] for q in cq):
                out[name][f'{cohort}_{k}'] = None
                continue
            ids = [sel[k][q] for q in cq]
            m = calculate_metrics([[chunks[c]['text'] for c in i] for i in ids], [gold_facts(queries[q]) for q in cq])
            m.update(coverage(ids, cq))
            m['seconds'] = statistics.mean(sec[k][q] for q in cq)
            m['short@10'] = sum(len(i) < 10 for i in ids)
            m['n'] = len(cq)
            out[name][f'{cohort}_{k}'] = m
(ROOT / 'outputs/all_results/ablation_abc.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
for name, v in out.items():
    print(name, 'missing B:', v['missing_B_questions'], 'questions,', v['missing_B_pairs'], 'pairs')
    for key in ('pooled_A', 'pooled_B', 'pooled_C', 'test_A', 'test_B', 'test_C'):
        m = v[key]
        print(f'  {key:9s}', 'n/a' if m is None else ' '.join(f"{x}={m[x]:.4f}" for x in
              ('complete@10', 'Hits@4', 'Hits@10', 'MAP@10', 'MRR@10', 'seconds')) + f" short={m['short@10']}")
