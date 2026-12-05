"""Small tests for candidate semantics and capped prefix-preserving top-up."""

from types import SimpleNamespace

from stage0_builder import StageLists, select


class FixtureRetrieval:
    def __init__(self):
        self.queries = [{'query': 'What did the outlets report?'}]
        self.whole = {0: list(range(100))}
        self.backfill = {0: [100, 101]}
        self.calls = []

    def prepare(self, qids):
        self.calls.append(('whole', qids))

    def _rule_claims(self, qid):
        return ['The local company reported rising revenue']

    def _claim_lists(self, texts, hybrid):
        self.calls.append(('claims', texts, hybrid))
        return {text: [100 + index] for index, text in enumerate(texts)}


def test_builder_uses_training_heads_and_rule_fallback():
    retriever = FixtureRetrieval()
    builder = StageLists(retriever)
    question = 'Which companies reported higher quarterly revenue?'
    rows = builder.build_many([(0, question), (0, '')])
    assert retriever.calls == [('whole', [0]), ('claims', [question, *retriever._rule_claims(0)], True)]
    assert rows[0]['lists'] == [list(range(100)), [100]]
    assert rows[1]['fallback'] and rows[1]['backfill'] == [100, 101]
    legacy = builder.build_many([(0, None)], hybrid=False, crop_whole=True)[0]
    assert not legacy['fallback'] and legacy['lists'][0] == list(range(60))
    assert retriever.calls[-1][-1] is False


def test_topup_preserves_capped_prefix_for_all_modes():
    chunks = [{'article_id': key} for key in 'aaabcd']
    builder = SimpleNamespace(retrieval=SimpleNamespace(chunks=chunks))
    bundle = {'qid': 0, 'texts': ['whole', 'claim'], 'lists': [[0, 1, 2], [1, 3]],
              'backfill': [2, 4, 3, 5]}
    logits = {('whole', 0): 0, ('whole', 1): 2, ('whole', 2): 1, ('whole', 3): 3,
              ('claim', 1): 0, ('claim', 3): 1}
    for mode, expected in {'A': [0, 1, 3], 'B': [3, 1, 2], 'C': [1, 3, 2]}.items():
        assert select(builder, bundle, mode, False, logits, k=5) == (expected, 0)
        assert select(builder, bundle, mode, True, logits, k=5) == (expected + [4, 5], 2)
        assert select(builder, bundle, mode, True, logits, k=2) == (expected[:2], 0)
