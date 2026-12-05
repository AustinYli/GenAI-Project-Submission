"""Use matched Stage 0 retrieval with caches isolated from prior experiments."""

from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import sys
from time import perf_counter


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
STAGED = ROOT / 'outputs' / 'reranker' / 'staged'
sys.path[:0] = [str(STAGED), str(ROOT)]

from hybrid_claims.split_training_retrieval import Retrieval
from stage0_builder import StageLists, select


class RankAwareRetrieval(Retrieval):
    def __init__(self):
        super().__init__(out_dir=OUT / 'retrieval')
        self.gpu_seconds = 0.0

    def _query_vectors(self, texts):
        start = perf_counter()
        vectors = super()._query_vectors(texts)
        self.gpu_seconds += perf_counter() - start
        return vectors

    def _index_model(self):
        if self._index is not None:
            return self._index
        start = perf_counter()
        index = super()._index_model()
        self.gpu_seconds += perf_counter() - start
        old_search = index.search

        def timed_search(*args, **kwargs):
            start = perf_counter()
            result = old_search(*args, **kwargs)
            self.gpu_seconds += perf_counter() - start
            return result

        index.search = timed_search
        return index

    def close(self):
        if self._index is not None:
            del self._index.search
        super().close()


@contextmanager
def matched_lists():
    with RankAwareRetrieval() as retrieval:
        db = retrieval.cache.db
        if not db.execute('SELECT EXISTS(SELECT 1 FROM rankings)').fetchone()[0]:
            archive = STAGED / f'rankings_{retrieval.corpus_key}.sqlite3'
            with closing(sqlite3.connect(archive.as_uri() + '?mode=ro', uri=True)) as source:
                source.backup(db)
        yield StageLists(retrieval=retrieval)


def extend_backfill(builder, bundles, k):
    """Build the same deep whole-question list for extra shortfalls exposed by K=20."""
    retrieval = builder.retrieval
    short = sorted({bundle['qid'] for bundle in bundles if not bundle['backfill']
                    and len(select(builder, bundle, 'A', False, k=k)[0]) < k})
    if not short:
        return
    texts = {qid: retrieval.queries[qid]['query'] for qid in short}
    keys = {qid: f'{qid}\n{texts[qid]}' for qid in short}
    retrieval._prepare_backfill(short, texts, keys, {})
    for bundle in bundles:
        qid = bundle['qid']
        if qid in retrieval.backfill:
            bundle['backfill'] = retrieval.backfill[qid]
