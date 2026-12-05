"""Exercise reward batching, top-up, and trainer scope without a model."""

import pytest

import grpo_reward as reward_module


VALID = 'What did Alpha Company disclose during earnings?'
RULE = 'Which published source reported Alpha Company revenue?'


class FakeRetrieval:
    def __init__(self, **_kwargs):
        self.chunks = [{'text': f'Passage {i}', 'article_id': i} for i in range(12)]
        self.chunks[0] = {'text': 'The first fact appears here.', 'article_id': 0}
        self.chunks[4] = {'text': 'The second fact appears here.', 'article_id': 4}
        self._gold = {qid: ['first fact', 'second fact'] for qid in (0, 1)}
        self.whole = {qid: [0, 1, 2] for qid in (0, 1)}
        self.backfill = {qid: list(range(12)) for qid in (0, 1)}
        self.queries = [{'query': 'What did Alpha disclose?'}, {'query': 'What other things did Alpha disclose?'}]
        self.preparations = []
        self.claim_batches = []
        self.fallback_calls = []
        self.closed = False

    def prepare(self, ids):
        self.preparations.append(list(ids))

    def close(self):
        self.closed = True

    def _rule_claims(self, qid):
        self.fallback_calls.append(qid)
        return [RULE]

    def _claim_lists(self, texts, hybrid):
        assert hybrid is True
        self.claim_batches.append(list(texts))
        return {text: [3, 4] for text in self.claim_batches[-1]}


@pytest.fixture
def reward(monkeypatch):
    monkeypatch.setattr(reward_module, 'MatchedRetrieval', FakeRetrieval)
    return reward_module.GRPOReward([0], [1], test_qids=[2])


def test_reward_counts_full_gold_facts_and_preserves_exact_topup(reward):
    with reward:
        archive = reward.retrieval
        rows, = reward.score_gold_count([0], [[VALID] * 8])
        assert archive.preparations == [[0, 1]]
        assert archive.claim_batches == [[VALID] * 8]
        assert archive.fallback_calls == []
        for row in rows:
            assert row['reward'] == 2 and row['recall@10'] == 1 and row['complete@10'] == 1
            assert row['ids@10'] == [0, 3, 1, 4, 2, 5, 6, 7, 8, 9]
        reward.score_greedy([1], [VALID])
        assert archive.preparations == [[0, 1]]
    assert archive.closed


def test_invalid_training_and_greedy_outputs_never_use_gold_or_fallback(reward):
    with reward:
        groups, = reward.score_gold_count([0], [[VALID, *['Yes'] * 7]])
        assert groups[0]['reward'] == 2
        for row in [*groups[1:], *reward.score_greedy([1], ['Yes'])]:
            assert row['invalid'] and row['reward'] == row['complete@10'] == row['recall@10'] == 0
            assert row['ids@10'] == row['subquestions'] == []
        assert reward.retrieval.claim_batches == [[VALID], []]
        assert reward.retrieval.fallback_calls == []


def test_archived_check_only_preserves_historical_fallback(reward):
    with reward:
        rows, = reward._score([0], [['Yes']], allowed=reward.train, draws=1, archived=True)
        row, = rows
        assert row['invalid'] and row['subquestions'] == [RULE]
        assert row['reward'] == 2 and row['complete@10'] == 1 and row['recall@10'] == 1
        assert reward.retrieval.fallback_calls == [0]
        assert reward.retrieval.claim_batches == [[RULE]]


def test_reject_wrong_completion_count_and_questions_outside_role(reward):
    with pytest.raises(ValueError, match='disjoint'):
        reward_module.GRPOReward([0], [1], test_qids=[1])
    with reward:
        with pytest.raises(ValueError, match='8 completions'):
            reward.score_gold_count([0], [[VALID] * 7])
        with pytest.raises(ValueError, match='allowed question ID'):
            reward.score_gold_count([1], [[VALID] * 8])
        with pytest.raises(ValueError, match='allowed question ID'):
            reward.score_greedy([2], [VALID])
