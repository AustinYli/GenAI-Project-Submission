from math import isclose
import random

from build_pairs import choose_indices, first_positions, rank_reward


def draws(*values):
    return [{'reward': reward, 'subquestions': ['query'] * count} for reward, count in values]


def test_reward_uses_first_full_match_per_fact_and_counts_missing_as_zero():
    texts = ['supported-one', 'supported-one-and-supported-two', 'partial']
    positions = first_positions(texts, ['supported-one', 'supported-two', 'partial-fact'])
    assert positions == [1, 2, None]
    assert rank_reward(positions) == 0.5
    assert rank_reward([None, 20]) == 0.025


def test_pair_includes_threshold_and_rejects_smaller_difference():
    assert choose_indices(draws((0.30, 3), (0.20, 2)), random.Random(13)) == (0, 1)
    assert choose_indices(draws((0.299, 3), (0.20, 2)), random.Random(13)) is None


def test_ties_are_seeded_and_independent_of_subquestion_lengths():
    candidates = draws((0.50, 1), (0.50, 4), (0.20, 1), (0.20, 4))
    switched_lengths = draws((0.50, 4), (0.50, 1), (0.20, 4), (0.20, 1))
    expected = [choose_indices(candidates, random.Random(seed)) for seed in range(30)]
    actual = [choose_indices(switched_lengths, random.Random(seed)) for seed in range(30)]
    assert actual == expected
    assert {chosen for chosen, _ in expected} == {0, 1}
    assert {rejected for _, rejected in expected} == {2, 3}


def test_balance_chooses_near_best_by_length_and_applies_minimum_gap():
    candidates = draws((0.50, 1), (0.45, 3), (0.449, 4), (0.25, 4))
    assert choose_indices(candidates, random.Random(13), balance=True) == (1, 3)
    assert isclose(candidates[0]['reward'] - candidates[1]['reward'], 0.05)
    candidates = draws((0.40, 1), (0.36, 4), (0.29, 4))
    assert choose_indices(candidates, random.Random(13)) == (0, 2)
    assert choose_indices(candidates, random.Random(13), balance=True) is None
