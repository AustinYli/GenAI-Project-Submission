"""Look up GRPO reranker scores in frozen archives and save only new scores."""

from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from time import perf_counter


OUT = Path(__file__).resolve().parent
STAGED = OUT.parent / 'staged'
RANKAWARE = OUT.parent / 'rankaware'
sys.path[:0] = [str(STAGED), str(RANKAWARE)]

from rankaware_logits import matching_scores
from stage_logits import checkpoint_location, forward_missing, load_reranker


def score_pairs(pairs, chunks, *, checkpoint, batch_size=192):
    path, label = checkpoint_location(checkpoint)
    if path is None:
        raise ValueError('GRPO scoring requires a selected Stage 1 DPO reranker')
    requested = dict.fromkeys(pairs)
    cache = OUT / 'logits' / f'{label}.sqlite3'
    cache.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(cache, timeout=60)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS logits (query TEXT, chunk_id INTEGER, logit REAL, '
                   'seconds REAL, archived INTEGER, PRIMARY KEY(query, chunk_id))')
        local = {key: item for key, item, _ in matching_scores(db, requested, source_flag='archived')}
        result = dict(local)
        for archive in (RANKAWARE / 'logits' / cache.name, STAGED / 'logits' / cache.name):
            if archive.is_file() and result.keys() != requested.keys():
                with closing(sqlite3.connect(archive.as_uri() + '?mode=ro', uri=True)) as old:
                    missing = requested.keys() - result.keys()
                    result.update((key, value) for key, value, _ in matching_scores(old, missing, source_flag='0'))
        archived_count = len(result) - len(local)
        missing = [pair for pair in requested if pair not in result]
        print(f'{label}: {len(requested):,} requested, {archived_count:,} archived, '
              f'{len(local):,} GRPO cache hits, {len(missing):,} new', flush=True)
        elapsed = gpu_wall = 0.0
        if missing:
            started = perf_counter()
            model = load_reranker(path)
            fresh, elapsed = forward_missing(model, db, missing, chunks, batch_size)
            gpu_wall = perf_counter() - started
            result.update(fresh)
            del model
    if result.keys() != requested.keys():
        raise ValueError('Scoring did not return exactly the requested pairs')
    return result, {'requested_pairs': len(requested), 'archived_pairs': archived_count,
                    'staged_pairs': len(local), 'new_pairs': len(missing),
                    'gpu_job_wall_seconds': gpu_wall, 'new_scoring_wall_seconds': elapsed,
                    'cache': cache.relative_to(OUT).as_posix()}
