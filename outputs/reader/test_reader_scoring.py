"""Regression tests for reader response parsing and support metrics."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from reader_scoring import is_yes_no, normalize_answer, parse_response, score


def test_squad_normalization_and_token_counts():
    assert normalize_answer('  An Empire, a THE-state!  ') == 'empire thestate'
    assert is_yes_no('YES!')
    assert not is_yes_no('Yes or no')
    result = score('Answer: red red green', 'Red Green Green', ['fact'], [])
    assert (result['em'], result['contains_accuracy']) == (0, 0)
    assert result['f1'] == pytest.approx(2 / 3)
    assert score('Answer: Yes, it was.', 'yes', ['fact'], [])['contains_accuracy'] == 1


def test_format_and_missing_answer_fallback():
    parsed = parse_response('\nA short name.\nCitations: [1]\n', 6)
    assert parsed['answer'] == 'A short name.'
    assert parsed['citations'] == [1]
    assert not parsed['format_compliant']
    assert parse_response('Answer: Yes\nCitations: [1][6]\n', 6)['format_compliant']
    assert not parse_response('Answer: Yes\n\nCitations: [1]', 6)['format_compliant']
    assert not parse_response('answer: Yes\ncitations: [1]', 6)['format_compliant']
    assert not parse_response('Answer:\nCitations: [1]', 6)['format_compliant']


def test_no_context_first_nonempty_line_can_have_optional_answer_label():
    for output, answer in (('Answer: No', 'No'), ('\n  OpenAI\nAnswer: A different name', 'OpenAI'),
                           ('\nanswer: West Ham United\nCitations: [1]', 'West Ham United')):
        result = parse_response(output, 0)
        assert result['answer'] == answer
        assert result['format_compliant']
    for output in ('', 'Answer:', 'Citations: [1]', 'Question: Where?', '---', 'Answer: ' + 'word ' * 13):
        assert not parse_response(output, 0)['format_compliant']


def test_citations_are_unique_and_invalid_counts_are_per_occurrence():
    parsed = parse_response('Answer: the 1999 title\nCitations: [2][1][2][0][-1][7][7]', 6)
    assert parsed['citations'] == [2, 1]
    assert parsed['citation_numbers'] == [2, 1, 2, 0, -1, 7, 7]
    assert parsed['valid_citations'] == 2
    assert parsed['invalid_citations'] == 4
    assert parsed['citation_occurrences'] == 7
    assert parse_response('Answer: yes\nCitations: 3', 0)['invalid_citations'] == 1


def test_grounded_em_requires_citing_all_facts_and_exact_answer():
    chunks = ['The east\n coast', 'irrelevant', 'the west coast']
    facts = ['east coast', 'west coast']
    both = score('Answer: The Major City\nCitations: [1][2][3][1]', 'major city', facts, chunks)
    one = score('Answer: The Major City\nCitations: [1][2]', 'major city', facts, chunks)
    partial = score('Answer: A major city downtown\nCitations: [1][3]', 'major city', facts, chunks)
    assert (both['em'], both['grounded_em'], both['complete']) == (1, 1, 1)
    assert both['supporting_citations'] == 2
    assert both['citation_precision'] == pytest.approx(2 / 3)
    assert (one['em'], one['grounded_em'], one['complete'], one['citation_precision']) == (1, 0, 1, 0.5)
    assert (partial['em'], partial['grounded_em'], partial['contains_accuracy']) == (0, 0, 1)
    assert score('Answer: Yes\nCitations: [1][2]', 'yes', ['east coast'], ['east', ' coast'])['grounded_em'] == 0


def test_no_context_no_citations_and_abstention():
    empty = score('Answer: Yes', 'yes', ['gold fact'], [])
    ungrounded = score('Answer: Yes\nCitations:', 'yes', ['gold fact'], ['gold fact'])
    refusal = score('Answer: I don’t know whether the answer is Yes.\nCitations: [1]',
                    'yes', ['gold fact'], ['gold fact'])
    assert (empty['em'], empty['complete'], empty['grounded_em'], empty['citation_precision']) == (1, 0, 0, 0)
    assert (ungrounded['em'], ungrounded['complete'], ungrounded['grounded_em']) == (1, 1, 0)
    assert refusal['abstention']
    assert all(refusal[key] == 0 for key in ('em', 'f1', 'contains_accuracy', 'grounded_em'))
