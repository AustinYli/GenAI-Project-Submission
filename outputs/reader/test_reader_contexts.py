"""Exercise sampling and oracle context rules without loading a model."""

import pytest

from reader_contexts import gold_chunk_index, make_gold_context, sample_stratified


def test_stratification_largest_remainder_and_input_order_stability():
    sizes = (30, 25, 15, 10, 9, 7)
    types = ('comparison_query', 'inference_query', 'temporal_query')
    questions = []
    folds = {}
    for cell, size in enumerate(sizes):
        fold, kind = f'fold_{1 + cell // 3}', types[cell % 3]
        for _ in range(size):
            folds[len(questions)] = fold
            questions.append({'question_type': kind})
    qids = list(folds)
    sample = sample_stratified(qids, questions, folds, 12)
    assert sample['n'] == len(set(sample['qids'])) == 12
    assert [cell['population'] for cell in sample['strata']] == list(sizes)
    assert [cell['sampled'] for cell in sample['strata']] == [4, 3, 2, 1, 1, 1]
    for cell in sample['strata']:
        assert all(folds[qid] == cell['fold'] and questions[qid]['question_type'] == cell['question_type']
                   for qid in cell['qids'])
    assert sample_stratified(list(reversed(qids)), questions, folds, 12) == sample
    assert sample_stratified(qids, questions, folds, 12, seed=17)['qids'] != sample['qids']


def test_stratification_rejects_duplicate_population():
    with pytest.raises(ValueError, match='unique population IDs'):
        sample_stratified([0, 0], [{'question_type': 'inference_query'}], {0: 'fold_1'}, 1)


def test_lowest_gold_index_confirms_full_match_after_shared_anchor():
    alpha = '0123456789ABCDEFfirst'
    beta = '0123456789ABCDEFsecond'
    chunks = [f'prefix{beta}suffix', f'{alpha}|{beta}|short', f'prefix{alpha}suffix']
    assert gold_chunk_index([alpha, beta, 'short', 'absent'], chunks) == {alpha: 1, beta: 0, 'short': 1}


def test_gold_deduplicates_mapped_chunks_and_skips_any_support_padding():
    facts = ['factA', 'factB', 'factC', 'absent']
    chunks = ['factC', 'factA|factB', 'factB', 'extra1', 'extra2', 'factC', 'extra3', 'extra4']
    first = gold_chunk_index(facts, chunks)
    picked = make_gold_context(facts, first, [6, 5, 1, 4, 3, 2, 7, 0], chunks, k=6)
    assert picked == [1, 0, 6, 4, 3, 7]
    with pytest.raises(ValueError, match='non-gold padding'):
        make_gold_context(facts, first, [0, 1, 2, 5], chunks, k=6)
