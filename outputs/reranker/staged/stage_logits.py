"""Resume query–chunk scoring in isolated caches keyed by the model weights."""

from contextlib import closing, nullcontext
import gc
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import sqlite3
from time import perf_counter

from stage0_builder import OUT, ROOT
from common.data import load_json
from common.rerank import CrossEncoderReranker
from hybrid_claims.reranker_step1 import MAX_LENGTH, MODEL, REVISION, lengths


MODEL_PATH = ROOT / 'cache/hf/hub/models--BAAI--bge-reranker-large/snapshots' / REVISION


def load_reranker(checkpoint=None):
    ranker = CrossEncoderReranker(str(MODEL_PATH), device='cuda', fp16=True, max_length=MAX_LENGTH)
    if checkpoint is not None:
        import torch
        from peft import PeftModel
        ranker.model = PeftModel.from_pretrained(ranker.model, str(checkpoint), is_trainable=False,
                                                autocast_adapter_dtype=False).to(dtype=torch.float16).eval()
    return ranker


def archive_databases():
    for archive in ('step1_rankings.json', 'dpo_c_rankings.json'):
        data = load_json(OUT.parent / archive)
        expected = {'reranker': MODEL, 'reranker_revision': REVISION, 'dtype': 'float16', 'max_length': MAX_LENGTH}
        if any(data['design'][field] != value for field, value in expected.items()):
            raise ValueError(f'Incompatible base-reranker cache in {archive}')
        filename = data['runtime']['logit_cache']
        if Path(filename).name != filename:
            raise ValueError(f'Unexpected cache location in {archive}')
        yield OUT.parent / filename


def base_archived_scores(pairs):
    """Read exact matching text and chunk keys without changing prior results."""
    remaining = set(pairs)
    for path in archive_databases():
        if not remaining:
            break
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as archive:
            for text, cid, logit, seconds in archive.execute('SELECT * FROM logits'):
                if (text, cid) in remaining:
                    remaining.remove((text, cid))
                    yield text, cid, logit, seconds


def checkpoint_location(checkpoint):
    if checkpoint is None:
        return None, 'base'
    path = (OUT / checkpoint).resolve()
    if not path.is_relative_to(OUT.resolve()):
        raise ValueError('Expected a checkpoint under the staged experiment folder')
    with (path / 'adapter_model.safetensors').open('rb') as stream:
        weights = file_digest(stream, 'sha256').hexdigest()
    signature = sha256((weights + (path / 'adapter_config.json').read_text(encoding='utf-8')).encode()).hexdigest()
    return path, signature[:20]


def forward_missing(ranker, db, missing, chunks, batch_size):
    import torch

    q_len = lengths(ranker.tokenizer, (q for q, _ in missing), lambda q: q)
    c_len = lengths(ranker.tokenizer, (c for _, c in missing), lambda c: chunks[c]['text'])
    special = ranker.tokenizer.num_special_tokens_to_add(pair=True)
    missing.sort(key=lambda pair: min(MAX_LENGTH, q_len[pair[0]] + c_len[pair[1]] + special))
    result = {}
    position = 0
    began = last_log = perf_counter()
    while position < len(missing):
        block = missing[position:position + batch_size]
        started = perf_counter()
        try:
            values = ranker.score_pairs([(text, chunks[cid]['text']) for text, cid in block], batch_size=len(block))
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            values = None
        if values is None:
            batch_size //= 2
            gc.collect()
            torch.cuda.empty_cache()
            print(f'Retrying with {batch_size} pairs per batch', flush=True)
            continue
        if not all(math.isfinite(value) for value in values):
            raise ValueError('Non-finite reranker score')
        if torch.cuda.memory_reserved() > 7 * (1024**3):
            torch.cuda.empty_cache()
        seconds = (perf_counter() - started) / len(block)
        rows = [(text, cid, value, seconds) for (text, cid), value in zip(block, values, strict=True)]
        with db:
            db.executemany('INSERT INTO logits VALUES (?, ?, ?, ?, 0)', rows)
        result.update(((text, cid), (value, duration)) for text, cid, value, duration in rows)
        position += len(rows)
        now = perf_counter()
        if now - last_log >= 30 or position == len(missing):
            print(f'{position:,}/{len(missing):,} newly scored at {position / (now - began):.1f} pairs/s', flush=True)
            last_log = now
    return result, perf_counter() - began


def score_pairs(pairs, chunks, *, checkpoint=None, batch_size=192):
    path, label = checkpoint_location(checkpoint)
    wanted = dict.fromkeys(pairs)
    cache_path = OUT / 'logits' / f'{label}.sqlite3'
    cache_path.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(cache_path, timeout=60)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS logits (query TEXT, chunk_id INTEGER, logit REAL, '
                   'seconds REAL, archived INTEGER, PRIMARY KEY(query, chunk_id))')
        result = {}
        archived_count = 0
        for query, cid, logit, seconds, archived in db.execute('SELECT * FROM logits'):
            if (query, cid) in wanted:
                result[query, cid] = logit, seconds
                archived_count += archived
        if path is None:
            copied = list(base_archived_scores(wanted.keys() - result.keys()))
            with db:
                db.executemany('INSERT INTO logits VALUES (?, ?, ?, ?, 1)', copied)
            result.update(((query, cid), (logit, seconds)) for query, cid, logit, seconds in copied)
            archived_count += len(copied)
        staged_count = len(result) - archived_count
        missing = [pair for pair in wanted if pair not in result]
        print(f'{label}: {len(wanted):,} requested, {archived_count:,} archive hits, '
              f'{staged_count:,} staged hits, {len(missing):,} new', flush=True)
        elapsed = gpu_wall = 0.0
        if missing:
            began = perf_counter()
            ranker = load_reranker(path)
            fresh, elapsed = forward_missing(ranker, db, missing, chunks, batch_size)
            gpu_wall = perf_counter() - began
            result.update(fresh)
            del ranker, fresh
    return result, {'requested_pairs': len(wanted), 'archived_pairs': archived_count,
                    'staged_pairs': staged_count, 'new_pairs': len(missing), 'new_scoring_wall_seconds': elapsed,
                    'gpu_job_wall_seconds': gpu_wall, 'cache': cache_path.relative_to(OUT).as_posix()}


def archived_scoring_batches(pairs):
    """Recover original FP16 batch order for a small set of archived pairs."""
    remaining = set(pairs)
    for path in archive_databases():
        if not remaining:
            break
        rankings = 'step1_rankings.json' if path.name.startswith('step1_') else 'dpo_c_rankings.json'
        runtime = load_json(OUT.parent / rankings)['runtime']
        batch_size = runtime['final_batch_size']
        copied = runtime.get('reused_step1_pairs', 0)
        batch_starts = set()
        with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as archive:
            for query, cid in sorted(remaining):
                row = archive.execute('SELECT rowid FROM logits WHERE query = ? AND chunk_id = ?',
                                      (query, cid)).fetchone()
                if row is None:
                    continue
                position = row[0] - copied - 1
                if not 0 <= position < runtime['new_pairs']:
                    raise ValueError(f'Unexpected row position in {path.name}')
                batch_starts.add(copied + 1 + (position // batch_size) * batch_size)
            for start in sorted(batch_starts):
                size = min(batch_size, copied + runtime['new_pairs'] - start + 1)
                batch = archive.execute('SELECT query, chunk_id, seconds FROM logits '
                                        'WHERE rowid >= ? AND rowid < ? ORDER BY rowid',
                                        (start, start + size)).fetchall()
                if len(batch) != size or len({seconds for _, _, seconds in batch}) != 1:
                    raise ValueError(f'Cannot reconstruct scoring batch starting at row {start} in {path.name}')
                keys = [(query, cid) for query, cid, _ in batch]
                requested_here = remaining.intersection(keys)
                remaining.difference_update(requested_here)
                yield keys, requested_here
    if remaining:
        raise ValueError(f'Cannot locate {len(remaining)} archived logits for original-batch replay')


def check_disabled_adapter(checkpoint, pairs, chunks, atol=0.03):
    """Check FP16 inference under the trained adapter's disabled context."""
    path, _ = checkpoint_location(checkpoint)
    requested = list(pairs)
    archived = {(text, cid): score for text, cid, score, _ in base_archived_scores(requested)}
    if len(requested) != 1000 or len(archived) != 1000:
        raise ValueError('The disabled-adapter check requires 1,000 archived pairs')
    started = perf_counter()
    inputs = [(text, chunks[cid]['text']) for text, cid in requested]
    bare = load_reranker()
    bare_scores = bare.score_pairs(inputs, batch_size=64)
    del bare
    ranker = load_reranker(path)
    with ranker.model.disable_adapter() if path is not None else nullcontext():
        scores = ranker.score_pairs(inputs, batch_size=64)
        identity = [abs(a - b) for a, b in zip(scores, bare_scores, strict=True)]
        if not all(math.isfinite(error) and error <= atol for error in identity):
            raise ValueError(f'Disabled and bare models differ on identical batches. Max error is {max(identity):g}')
        errors = {key: abs(score - archived[key]) for key, score in zip(requested, scores, strict=True)}
        regrouped_max = max(errors.values())
        replay = {key for key, error in errors.items() if error > atol}
        for batch, targets in archived_scoring_batches(replay):
            results = ranker.score_pairs([(text, chunks[cid]['text']) for text, cid in batch], batch_size=len(batch))
            errors.update((key, abs(value - archived[key])) for key, value in zip(batch, results, strict=True)
                          if key in targets)
    if not all(math.isfinite(error) and error <= atol for error in errors.values()):
        raise ValueError(f'Disabled adapter does not match the base cache. Max error is {max(errors.values()):g}')
    print(f'Archive check: {len(replay)} original-batch replays, '
          f'max archived error {max(errors.values()):.6f}, max same-batch model error {max(identity):.6f}', flush=True)
    return {'n': len(errors), 'absolute_tolerance': atol, 'max_absolute_error': max(errors.values()),
            'mean_absolute_error': sum(errors.values()) / len(errors), 'regrouped_max_absolute_error': regrouped_max,
            'original_batch_replays': len(replay), 'same_batch_model_max_error': max(identity),
            'gpu_job_wall_seconds': perf_counter() - started}
