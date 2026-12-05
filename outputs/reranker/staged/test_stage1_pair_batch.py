"""A shared negative score contributes to each group that uses it."""

from stage1_train import pack_pairs


def test_packed_pairs_keep_each_group_and_its_order():
    groups = [{'query': 'query', 'positive': 0, 'negatives': [1, 2, 3, 4]},
              {'query': 'query', 'positive': 5, 'negatives': [1, 2, 3, 6]}]
    pairs, positions = pack_pairs(groups)
    assert len(pairs) == 7
    assert [pairs[index][1] for index in positions] == [0, 1, 2, 3, 4, 5, 1, 2, 3, 6]
