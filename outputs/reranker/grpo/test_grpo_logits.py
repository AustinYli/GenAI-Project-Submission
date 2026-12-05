"""Verify exact GRPO score-cache reuse without touching archived databases."""

from contextlib import closing
import sqlite3

from grpo_logits import score_pairs


def make_archive(path, rows):
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute('CREATE TABLE logits (query TEXT, chunk_id INTEGER, logit REAL, '
                     'seconds REAL, archived INTEGER, PRIMARY KEY(query, chunk_id))')
        conn.executemany('INSERT INTO logits VALUES (?, ?, ?, ?, ?)', rows)


def test_frozen_scores_match_adapter_and_pair_and_remain_read_only(tmp_path, monkeypatch):
    import grpo_logits

    rankaware = tmp_path / 'rankaware'
    staged = tmp_path / 'staged'
    fresh = tmp_path / 'grpo'
    fresh.mkdir()
    preferred_db = rankaware / 'logits' / 'selected.sqlite3'
    earlier_db = staged / 'logits' / 'selected.sqlite3'
    other_db = staged / 'logits' / 'other.sqlite3'
    make_archive(preferred_db, [('question', 1, 1.5, 0.1, 0)])
    make_archive(earlier_db, [('question', 1, 1.6, 0.2, 0), ('another', 2, 2.5, 0.3, 0)])
    with closing(sqlite3.connect(other_db)) as db, db:
        db.execute('CREATE TABLE unused (irrelevant INTEGER)')
    originals = {path: path.read_bytes() for path in (preferred_db, earlier_db, other_db)}
    monkeypatch.setattr(grpo_logits, 'RANKAWARE', rankaware)
    monkeypatch.setattr(grpo_logits, 'STAGED', staged)
    monkeypatch.setattr(grpo_logits, 'OUT', fresh)
    checkpoint = tmp_path / 'adapter'
    monkeypatch.setattr(grpo_logits, 'checkpoint_location', lambda _: (checkpoint, 'selected'))
    monkeypatch.setattr(grpo_logits, 'load_reranker', lambda path: path)

    calls = []

    def forward(model, db, missing, chunks, batch_size):
        assert model == checkpoint and missing == [('question', 2)]
        calls.append(missing)
        db.execute('INSERT INTO logits VALUES (?, ?, ?, ?, 0)', ('question', 2, 3.5, 0.4))
        db.commit()
        return {('question', 2): (3.5, 0.4)}, 0.4

    monkeypatch.setattr(grpo_logits, 'forward_missing', forward)
    requested = [('question', 1), ('another', 2), ('question', 2)]
    scores, runtime = score_pairs(requested, [], checkpoint=checkpoint)
    assert scores == {('question', 1): (1.5, 0.1), ('another', 2): (2.5, 0.3), ('question', 2): (3.5, 0.4)}
    assert (runtime['archived_pairs'], runtime['staged_pairs'], runtime['new_pairs']) == (2, 0, 1)
    reused, runtime = score_pairs(requested, [], checkpoint=checkpoint)
    assert reused == scores and len(calls) == 1
    assert (runtime['archived_pairs'], runtime['staged_pairs'], runtime['new_pairs']) == (2, 1, 0)
    assert all(path.read_bytes() == before for path, before in originals.items())
