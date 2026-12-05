"""Score the two frozen, untrained baselines on the pooled CV question set."""

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'hf'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')

from common.data import gold_facts, is_answerable, load_chunks, load_json, load_queries
from common.metrics import all_metrics
from hybrid_claims.llm_compare import BUDGET_RULE
from hybrid_claims.llm_generate import DESIGN
from hybrid_claims.split_training_retrieval import Retrieval


OUT = Path(__file__).parent
STEP1 = OUT.parent / 'step1'
BGE = OUT.parents[1] / 'llm_decomp_vs_hyde'
ORIGINAL_CACHE = OUT.parent / 'retrieval'
COPIED_CACHE = OUT / 'retrieval'
DEMONSTRATIONS = (164, 654, 1006, 1966)
SYSTEMS = {'A': 'Whole-question hybrid', 'B': 'Rule split'}
BGE_SYSTEMS = {**SYSTEMS, 'C_hybrid': 'Qwen2.5-3B BF16 zero-shot splitting with hybrid sub-search'}
METRICS = ('complete@10', 'recall@10', 'Hits@10', 'MRR@10', 'Hits@4')


def archive_sources(backend):
    if backend == 'bge':
        return [BGE / f'{fold}_per_question.json' for fold in ('dev', 'test')]
    return [STEP1 / f'e5_{fold}_rankings.json' for fold in ('dev', 'test')]


def archived_ranks(backend, systems):
    out = {name: {} for name in systems}
    for path in archive_sources(backend):
        source = load_json(path)
        for name in systems:
            if backend == 'bge':
                rows = [(row['qid'], row['system'][name]) for row in source]
            else:
                rows = [(int(qid), row) for qid, row in source[name].items()]
            for qid, row in rows:
                if qid in out[name]:
                    raise ValueError(f'Duplicate qid {qid} in {path}')
                out[name][qid] = row['ids@10']
    if any(rows.keys() != out['A'].keys() for rows in out.values()):
        raise ValueError(f'Mismatched archived qids for {backend}')
    return out


def recover_e5(missing, device):
    if not missing:
        return {}
    with Retrieval(backend='e5', device=device, out_dir=COPIED_CACHE) as retriever:
        cache_name = f'rankings_{retriever.corpus_key}.sqlite3'
        source_path = ORIGINAL_CACHE / cache_name
        with closing(sqlite3.connect(source_path.resolve().as_uri() + '?mode=ro', uri=True)) as source:
            source.backup(retriever.cache.db)
        file = f'e5_passages_{retriever.corpus_key}.npy'
        index_path = COPIED_CACHE / file
        if not index_path.exists():
            temporary = index_path.with_suffix('.tmp.npy')
            shutil.copyfile(ORIGINAL_CACHE / file, temporary)
            temporary.replace(index_path)
        return retriever.score_baselines(missing)


def score(ranks, eligible, chunks, gold):
    if ranks.keys() != eligible:
        raise ValueError('The rankings must cover exactly the eligible qids')
    retrieved = []
    for qid in sorted(eligible):
        ids = ranks[qid]
        if len(ids) != 10 or len(set(ids)) != 10 or any(not 0 <= cid < len(chunks) for cid in ids):
            raise ValueError(f'Qid {qid} needs exactly 10 unique chunk IDs from the corpus')
        articles = Counter(chunks[cid]['article_id'] for cid in ids)
        if max(articles.values()) > DESIGN['cap']:
            raise ValueError(f'Qid {qid} exceeds the article cap')
        retrieved.append([chunks[cid]['text'] for cid in ids])
    values = all_metrics(retrieved, gold, ks=(10,))
    return {key: values[key] for key in ('n', *METRICS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    queries = load_queries()
    answerable = {q['qid'] for q in queries if is_answerable(q)}
    eligible = answerable.difference(DEMONSTRATIONS)
    if len(eligible) != 2251 or not set(DEMONSTRATIONS) <= answerable:
        raise ValueError('Unexpected eligible questions or demonstration IDs')

    systems_by_backend = {'bge': BGE_SYSTEMS, 'e5': SYSTEMS}
    ranks = {backend: archived_ranks(backend, systems) for backend, systems in systems_by_backend.items()}
    if not eligible <= ranks['bge']['A'].keys():
        raise ValueError('BGE archive does not cover every eligible qid')
    missing = sorted(eligible - ranks['e5']['A'].keys())
    recovered = recover_e5(missing, args.device)
    if set(recovered) != set(missing):
        raise ValueError('Unexpected e5 recovery coverage')
    chunks = load_chunks()
    gold = [gold_facts(queries[qid]) for qid in sorted(eligible)]

    results = {}
    coverage = {}
    for backend, systems in ranks.items():
        archived = eligible & systems['A'].keys()
        coverage[backend] = {
            'archive_sources': [str(path.relative_to(ROOT)) for path in archive_sources(backend)],
            'eligible_qids_archived': len(archived),
            'newly_retrieved_qids': missing if backend == 'e5' else [],
            'new_retrieval_device': args.device if backend == 'e5' and missing else None,
        }
        results[backend] = {}
        for name, archived_rows in systems.items():
            covered = {qid: archived_rows[qid] for qid in archived}
            if backend == 'e5':
                covered.update({qid: row[name]['ids@10'] for qid, row in recovered.items()})
            results[backend][name] = {'system': systems_by_backend[backend][name],
                                      **score(covered, eligible, chunks, gold)}

    report = {
        'dataset': 'MultiHop-RAG',
        'n_answerable': len(answerable),
        'excluded_demo_qids': DEMONSTRATIONS,
        'eligible_qids': sorted(eligible),
        'coverage': coverage,
        'recovered_e5_ranks': {qid: {name: row['ids@10'] for name, row in systems.items()}
                              for qid, systems in recovered.items()},
        'retrieval': {
            'K': 10,
            'bm25_k1': DESIGN['bm25_k1'], 'bm25_b': DESIGN['bm25_b'],
            'whole_depth': DESIGN['whole_depth'], 'extra_depth': DESIGN['extra_depth'],
            'rrf_k': DESIGN['rrf_k'], 'max_chunks_per_article': DESIGN['cap'],
            'backfill_depth': BUDGET_RULE['backfill_depth'],
            'dense_dtype': 'fp32',
        },
        'pooled': results,
    }
    path = OUT / 'baselines.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for backend, rows in results.items():
        for row in rows.values():
            print(f'{backend:3} {row["system"]:22}', *(f'{row[key]:.4f}' for key in METRICS))
    print(f'Saved {path}')


if __name__ == '__main__':
    main()
