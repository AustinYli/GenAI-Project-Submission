"""Parse reader responses and score answer correctness and cited evidence."""

from collections import Counter
import re
import string

from common.metrics import facts_found


_ARTICLES = re.compile(r'\b(?:a|an|the)\b')
_PUNCTUATION = str.maketrans('', '', string.punctuation)
_INTEGER = re.compile(r'(?<!\d)[+-]?\d+')
NO_CONTEXT_MAX_WORDS = 12
_ABSTENTIONS = {
    'cannot be determined', 'insufficient', 'na', 'no information', 'none provided', 'not applicable', 'not available',
    'not given', 'not mentioned', 'not provided', 'not specified', 'not stated', 'undetermined',
    'unclear', 'unknown', 'unsure', 'unanswerable',
}
_ABSTENTION_PHRASE = re.compile(
    r'\b(?:insufficient|not enough) (?:information|info|context|evidence|data|details?)\b'
    r'|\b(?:cannot|can not|cant|unable to) (?:answer|determine|tell)\b'
    r'|\b(?:i do not know|i dont know|i am not sure|im not sure|cannot be determined)\b'
    r'|\b(?:not possible to answer|not possible to determine|answer is unknown)\b'
    r'|\b(?:do not|does not|dont|doesnt) (?:provide|contain|give) (?:enough|sufficient) '
    r'(?:information|context|evidence|data|details?)\b'
)


def normalize_answer(answer):
    """Apply the SQuAD lowercase, punctuation, article, and whitespace rules."""
    text = answer.lower().translate(_PUNCTUATION)
    return ' '.join(_ARTICLES.sub(' ', text).split())


def is_yes_no(gold_answer):
    return normalize_answer(gold_answer) in ('yes', 'no')


def abstained(answer):
    text = normalize_answer(answer.replace('’', "'"))
    return text in _ABSTENTIONS or bool(_ABSTENTION_PHRASE.search(text))


def parse_response(output, k):
    """Parse a first-line no-context answer or a labeled two-line passage answer."""
    if type(k) is not int or k < 0:
        raise ValueError('Citation bounds require a nonnegative integer context size')
    lines = [line.strip() for line in output.strip().splitlines()]
    first_line = next((line for line in lines if line), '')
    label = 'answer:'
    if k:
        answer = next((line[len(label):].strip() for line in lines if line.lower().startswith(label)), first_line)
        compliant = (len(lines) == 2 and lines[0].startswith('Answer:') and bool(answer)
                     and lines[1].startswith('Citations:'))
    else:
        answer = first_line[len(label):].strip() if first_line.lower().startswith(label) else first_line
        compliant = (1 <= len(answer.split()) <= NO_CONTEXT_MAX_WORDS and any(char.isalnum() for char in answer)
                     and not answer.lower().startswith(('citations:', 'question:')))
    citation_line = next((line[len('Citations:'):] for line in lines if line.lower().startswith('citations:')), '')
    numbers = [int(token) for token in _INTEGER.findall(citation_line)]
    citations = list(dict.fromkeys(number for number in numbers if 1 <= number <= k))
    return {
        'answer': answer,
        'citation_numbers': numbers,
        'citations': citations,
        'valid_citations': len(citations),
        'citation_occurrences': len(numbers),
        'invalid_citations': sum(number < 1 or number > k for number in numbers),
        'format_compliant': compliant,
        'abstention': abstained(answer),
    }


def token_f1(answer, gold):
    """Return the SQuAD overlap F1 of two already-normalized answers."""
    predicted, expected = answer.split(), gold.split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * overlap / (len(predicted) + len(expected))


def score(output, gold_answer, gold_facts, chunk_texts):
    """Score one answer against the gold string and the ranked chunk texts it saw."""
    result = parse_response(output, len(chunk_texts))
    answer = normalize_answer(result['answer'])
    gold = normalize_answer(gold_answer)
    answered = bool(answer) and not result['abstention']
    em = int(answered and answer == gold)
    cited = [chunk_texts[number - 1] for number in result['citations']]
    supporting = sum(any(facts_found([chunk], gold_facts, 1)) for chunk in cited)
    result.update(
        em=em,
        f1=token_f1(answer, gold) if answered else 0.0,
        contains_accuracy=int(answered and bool(gold) and gold in answer),
        grounded_em=int(bool(em and cited and gold_facts and all(facts_found(cited, gold_facts, len(cited))))),
        complete=int(bool(gold_facts and all(facts_found(chunk_texts, gold_facts, len(chunk_texts))))),
        supporting_citations=supporting,
        citation_precision=supporting / len(cited) if cited else 0.0,
    )
    return result
