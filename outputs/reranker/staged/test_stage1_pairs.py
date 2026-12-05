"""Targeted tests for staged reranker pair labels and negative draws."""

from copy import deepcopy

import pytest

from stage1_pairs import build_groups, needed_base_pairs, pair_pools


def example():
    def chunk(article, text):
        return {'article_id': article, 'title': article, 'text': text}

    chunks = [chunk('a', 'Alpha found a discount.'), chunk('a', 'More about Alpha'),
              chunk('b', 'Beta reported revenue.'), chunk('b', 'More about Beta'),
              chunk('other', 'Alpha found a discount.'), chunk('other', 'Adjacent to an unlabeled copy'),
              chunk('x', 'A different subject.'), chunk('y', 'Some other article.'),
              chunk('z', 'Irrelevant article.'), chunk('w', 'Irrelevant detail.'),
              chunk('c', 'Gamma\n announced a date.'), chunk('c', 'More about Gamma.')]
    query = 'What did the three newspapers find?'
    evidence = [{'title': 'a', 'source': 'Alpha News', 'fact': 'Alpha found a discount.'},
                {'title': 'b', 'source': 'Beta Times', 'fact': 'Beta reported revenue.'},
                {'title': 'c', 'source': 'Gamma Daily', 'fact': 'Gamma announced a date.'}]
    queries = [{'query': query, 'evidence_list': evidence}]
    texts = [query, 'What did aLPha NEWS find?', 'What did Beta Times and Alpha Newsletter report?']
    lists = [[0, 2, 10, 1, 5, 6, 7, 8, 9], [2, 7, 0, 8, 5], [0, 2, 3, 9, 6]]
    return {'qid': 0, 'texts': texts, 'lists': lists}, chunks, queries


def test_unique_outlet_owner_and_article_negatives():
    bundle, chunks, queries = example()
    whole, first, second = pair_pools([bundle], chunks, queries, allowed_qids=[0])
    # A unique outlet mention beats higher support ranks in other lists.
    assert whole['positives'] == [0, 2, 10]
    assert first['positives'] == [0] and second['positives'] == [2]
    # Sibling chunks and copies in articles that contain gold outside the pool are excluded.
    assert whole['negatives'] == [6, 7, 8, 9]
    assert first['negatives'] == [7, 8] and second['negatives'] == [9, 6]
    assert first['eligible_fact_indices'] == [0] and second['eligible_fact_indices'] == [1]


@pytest.mark.parametrize('texts', [
    ['What did Alpha News find?', 'What did Alpha News and Beta Times report?'],
    ['What did Alpha Newsletter find?', 'What did Beta Times report?'],
])
def test_ambiguous_or_absent_mentions_resolve_by_best_fact_rank(texts):
    bundle, chunks, queries = example()
    bundle['texts'][1:] = texts
    _, first, second = pair_pools([bundle], chunks, queries)
    assert not first['positives'] and second['positives'] == [0, 2]


def test_training_pool_guard_rejects_test_qid_and_duplicates():
    bundle, chunks, queries = example()
    with pytest.raises(ValueError, match='out-of-fold'):
        pair_pools([bundle], chunks, queries, allowed_qids=[])
    with pytest.raises(ValueError, match='duplicate'):
        pair_pools([bundle, deepcopy(bundle)], chunks, queries)


def test_group_order_references_seed_and_no_negatives():
    pool = {'qid': 8, 'query': 'raw', 'list_index': 1, 'positives': [0, 1], 'negatives': [2, 3, 4, 5, 6]}
    skipped = {'qid': 8, 'query': 'no candidates', 'list_index': 2, 'positives': [7], 'negatives': []}
    scores = {('raw', i): v for i, v in enumerate([0.5, 0.4, 2.0, 4.0, 4.0, 0.5, -1.5])}
    assert set(needed_base_pairs([pool, skipped])) == set(scores)
    groups, stats = build_groups([pool, skipped], scores)
    assert groups == build_groups([pool, skipped], scores)[0]
    for i, group in enumerate(groups):
        assert group['positive'] == i and group['negatives'][:3] == [3, 4, 2]
        assert group['negatives'][3] in (5, 6) and len(set(group['negatives'])) == 4
        assert group['references'] == [scores['raw', i], *(scores['raw', j] for j in group['negatives'])]
    assert stats['groups'] == 2 and stats['skipped_lists'] == 1 and stats['groups_with_repeated_negatives'] == 0


def test_shortage_cycles_hard_negatives_to_preserve_four_draws():
    pool = {'qid': 8, 'query': 'raw', 'list_index': 0, 'positives': [0], 'negatives': [1, 2]}
    scores = {('raw', 0): 0.5, ('raw', 1): -0.5, ('raw', 2): 0.0}
    groups, stats = build_groups([pool], scores)
    assert groups[0]['negatives'][:3] == [2, 1, 2]
    assert len(groups[0]['negatives']) == 4 and set(groups[0]['negatives']) == {1, 2}
    assert stats['groups_with_repeated_negatives'] == 1
