"""Reuse fixed reranker scores while isolating any new scores in this experiment."""

from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from time import perf_counter


OUT = Path(__file__).resolve().parent
STAGED = OUT.parent / 'staged'
sys.path.insert(0, str(STAGED))

from stage_logits import base_archived_scores, checkpoint_location, forward_missing, load_reranker


def matching_scores(db, keys, *, source_flag):
    texts = list(dict.fromkeys(text for text, _ in keys))
    for start in range(0, len(texts), 300):
        block = texts[start:start + 300]
        placeholders = ','.join('?' for _ in block)
        rows = db.execute(f'SELECT query, chunk_id, logit, seconds, {source_flag} FROM logits '
                          f'WHERE query IN ({placeholders})', block)
        for query, cid, logit, seconds, archived in rows:
            key = query, cid
            if key in keys:
                yield key, (logit, seconds), archived


def score_pairs(pairs, chunks, *, checkpoint=None, batch_size=192):
    path, name = checkpoint_location(checkpoint)
    requested = dict.fromkeys(pairs)
    cache = OUT / 'logits' / f'{name}.sqlite3'
    cache.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(cache, timeout=60)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS logits (query TEXT, chunk_id INTEGER, logit REAL, '
                   'seconds REAL, archived INTEGER, PRIMARY KEY(query, chunk_id))')
        local = list(matching_scores(db, requested, source_flag='archived'))
        results = {key: val for key, val, _ in local}
        borrowed = {}
        archive = STAGED / 'logits' / cache.name
        if archive.is_file() and len(results) < len(requested):
            with closing(sqlite3.connect(archive.as_uri() + '?mode=ro', uri=True)) as old:
                borrowed.update((key, val) for key, val, _ in matching_scores(
                    old, requested.keys() - results.keys(), source_flag='1'))
        if path is None and len(results) + len(borrowed) < len(requested):
            borrowed.update(((text, cid), (value, seconds)) for text, cid, value, seconds in
                            base_archived_scores(requested.keys() - results.keys() - borrowed.keys()))
        with db:
            db.executemany('INSERT INTO logits VALUES (?, ?, ?, ?, 1)',
                           ((*key, *val) for key, val in borrowed.items()))
        results.update(borrowed)
        archived_count = len(borrowed) + sum(archived for _, _, archived in local)
        staged_count = len(results) - archived_count
        missing = [pair for pair in requested if pair not in results]
        print(f'{name}: {len(requested):,} requested, {archived_count:,} archive hits, '
              f'{staged_count:,} rank-aware hits, {len(missing):,} new', flush=True)
        gpu_wall = elapsed = 0.0
        if missing:
            started = perf_counter()
            ranker = load_reranker(path)
            fresh, elapsed = forward_missing(ranker, db, missing, chunks, batch_size)
            gpu_wall = perf_counter() - started
            results.update(fresh)
            del ranker
    return results, {'requested_pairs': len(requested), 'archived_pairs': archived_count,
                     'staged_pairs': staged_count, 'new_pairs': len(missing), 'new_scoring_wall_seconds': elapsed,
                     'gpu_job_wall_seconds': gpu_wall, 'cache': cache.relative_to(OUT).as_posix()}
