"""Use the splitter's training retrieval for every staged experiment arm."""

from collections import Counter
from contextlib import closing
from itertools import chain
from pathlib import Path
import sqlite3
import sys
from time import perf_counter


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

from common.data import load_json
from hybrid_claims import run
from hybrid_claims.llm_compare import valid_lines
from hybrid_claims.llm_generate import DESIGN, write_json
from hybrid_claims.reranker_dpo_c_candidates import ARMS, cv_sources, raw_decompositions
from hybrid_claims.split_training_retrieval import Retrieval


CV = ROOT / 'outputs' / 'split_training' / 'cv'
CAP = DESIGN['cap']
SYSTEMS = ('rules', *ARMS)


class StageLists:
    def __init__(self, retrieval=None):
        self.retrieval = retrieval or Retrieval(out_dir=OUT)
        if retrieval is None:
            source = CV / 'retrieval' / f'rankings_{self.retrieval.corpus_key}.sqlite3'
            db = self.retrieval.cache.db
            if not db.execute('SELECT EXISTS(SELECT 1 FROM rankings)').fetchone()[0]:
                with closing(sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True)) as archive:
                    archive.backup(db)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.retrieval.close()

    def build_many(self, entries, *, hybrid=True, crop_whole=False):
        """Build in input order. A missing completion designates an explicit rule split."""
        entries = list(entries)
        if not entries:
            return []
        retriever = self.retrieval
        qids = list(dict.fromkeys(qid for qid, _ in entries))
        start = perf_counter()
        retriever.prepare(qids)
        whole_seconds = (perf_counter() - start) / len(qids)
        splits = []
        for qid, raw in entries:
            start = perf_counter()
            lines = valid_lines(raw) if raw is not None else []
            fallback = raw is not None and not lines
            texts = lines or retriever._rule_claims(qid)
            whole = retriever.whole[qid]
            splits.append((qid, texts, whole[:DESIGN['extra_depth']] if crop_whole else whole, fallback,
                           perf_counter() - start))
        unique_claims = list(dict.fromkeys(chain.from_iterable(texts for _, texts, *_ in splits)))
        start = perf_counter()
        claims = retriever._claim_lists(unique_claims, hybrid)
        claim_seconds = (perf_counter() - start) / max(1, len(unique_claims))
        return [{'qid': qid, 'texts': [retriever.queries[qid]['query'], *texts],
                 'lists': [whole, *(claims[text] for text in texts)],
                 'backfill': retriever.backfill.get(qid, []), 'fallback': fallback,
                 'candidate_seconds': whole_seconds + elapsed + claim_seconds * len(set(texts))}
                for qid, texts, whole, fallback, elapsed in splits]


def select(builder, bundle, mode, top_up, logits=None, k=10):
    """Apply the shared capped picker to the list order required by the system."""
    lists = bundle['lists']
    texts = bundle['texts']
    if mode == 'B':
        union = list(dict.fromkeys(chain.from_iterable(lists)))
        lists = [sorted(union, key=lambda chunk: -logits[(texts[0], chunk)])]
    elif mode == 'C':
        lists = [sorted(ids, key=lambda chunk: -logits[(text, chunk)])
                 for text, ids in zip(texts, lists, strict=True)]
    elif mode != 'A':
        raise ValueError(f'Unknown selection mode {mode!r}')
    chunks = builder.retrieval.chunks
    picked = run.pick(lists, k, chunks, CAP)
    initial = len(picked)
    if top_up and initial < k:
        picked = run.pick([picked + bundle['backfill']], k, chunks, CAP)
        if len(picked) != k:
            raise ValueError(f'Whole-question top-up exhausted for qid {bundle["qid"]}, budget {k}')
    return picked, len(picked) - initial


def prepare_oof(builder):
    manifest = load_json(CV / 'folds.json')
    qids = manifest['eligible_qids']
    decompositions = raw_decompositions(manifest['folds'], cv_sources())
    if len(qids) != 2251 or any(set(raw) != set(qids) for raw in decompositions.values()):
        raise ValueError('Unexpected out-of-fold coverage')
    entries = [(qid, None if name == 'rules' else decompositions[name][qid][0])
               for qid in qids for name in SYSTEMS]
    bundles = builder.build_many(entries)
    return [{'qid': qid, 'systems': {name: {**bundle, 'split_seconds':
                                           0.0 if name == 'rules' else decompositions[name][qid][1]}
                                    for name, bundle in zip(SYSTEMS, bundles[start:start + len(SYSTEMS)], strict=True)}}
            for start, qid in zip(range(0, len(bundles), len(SYSTEMS)), qids, strict=True)]


def warm_rule_cache(builder):
    retriever = builder.retrieval
    qids = load_json(CV / 'folds.json')['eligible_qids']
    texts = list(dict.fromkeys(chain.from_iterable(retriever._rule_claims(qid) for qid in qids)))
    dense = load_json(ROOT / 'cache' / 'hybrid_claims_verify' / 'bge_claim_top60.json')
    depth = DESIGN['extra_depth']
    scope = retriever._scope('claim_hybrid')
    old = retriever.cache.get(scope, texts)
    fused = {text: retriever._fuse(text, dense[text], depth)[:depth] for text in texts if text in dense}
    if any(old[text] != fused[text] for text in old.keys() & fused.keys()):
        raise ValueError('Archived rule dense ranks and training-cache hybrid ranks disagree')
    missing = {text: ids for text, ids in fused.items() if text not in old}
    retriever.cache.store(scope, missing)
    return {'rule_texts': len(texts), 'hybrid_overlap_verified': len(old.keys() & fused.keys()),
            'hybrid_lists_seeded': len(missing)}


def validate_oof_topup(builder, rows):
    short = {name: {str(k): 0 for k in (10, 6)} for name in SYSTEMS}
    contexts = 0
    for row in rows:
        for name, bundle in row['systems'].items():
            top10, _ = select(builder, bundle, 'A', True, k=10)
            for k in (10, 6):
                ids, filled = select(builder, bundle, 'A', True, k=k)
                articles = Counter(builder.retrieval.chunks[cid]['article_id'] for cid in ids)
                if len(ids) != k or len(set(ids)) != k or max(articles.values()) > CAP or ids != top10[:k]:
                    raise ValueError(f'Context invariant failed for {name}, qid {row["qid"]}, K={k}')
                short[name][str(k)] += bool(filled)
                contexts += 1
    return {'contexts_checked': contexts, 'topup_question_counts': short}


if __name__ == '__main__':
    with StageLists() as builder:
        cache = warm_rule_cache(builder)
        print(cache, flush=True)
        rows = prepare_oof(builder)
        checks = validate_oof_topup(builder, rows)
    write_json(OUT / 'stage0_matched_candidates.json', {'rows': rows})
    write_json(OUT / 'stage0_topup_checks.json', {**checks, 'rule_cache': cache})
    print(checks, flush=True)
