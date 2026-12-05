"""Build fold-local retrieval training pairs for the staged cross-encoder."""

from collections import Counter, defaultdict
from itertools import chain, cycle, islice
import math
import random
import re


HARD_NEGATIVES = 3
RANDOM_NEGATIVES = 1


def normalized_support(text):
    return text.replace(' ', '').replace('\n', '')


def outlet_pattern(outlet):
    normalized = ' '.join(outlet.split())
    return re.compile(rf'(?<!\w){re.escape(normalized)}(?!\w)', re.IGNORECASE)


def fact_owners(evidence, lists, texts, hits, patterns):
    """Prefer a unique outlet name when the fact occurs in the sub-query pool."""
    names = [' '.join(text.split()) for text in texts]
    owners = []
    for fact, support in enumerate(evidence):
        ranking = [(rank, slot) for slot, ids in enumerate(lists[1:], start=1)
                   for rank, cid in enumerate(ids) if fact in hits[cid]]
        if not ranking:
            owners.append(0)
            continue
        outlet = support['source']
        if outlet not in patterns:
            patterns[outlet] = outlet_pattern(outlet)
        named = [slot for slot, text in enumerate(names[1:], start=1)
                 if outlet.strip() and patterns[outlet].search(text)]
        owners.append(named[0] if len(named) == 1 else min(ranking)[1])
    return owners


def pair_pools(bundles, chunks, queries, *, allowed_qids=None):
    """Return positive and negative candidates for every list, including empty lists."""
    chunks_norm = [normalized_support(chunk['text']) for chunk in chunks]
    article_by_chunk = [chunk['article_id'] for chunk in chunks]
    by_article, by_title = defaultdict(list), defaultdict(set)
    for chunk, normalized in zip(chunks, chunks_norm, strict=True):
        article = chunk['article_id']
        by_article[article].append(normalized)
        by_title[chunk['title']].add(article)
    # The separator keeps support matching within one indexed chunk.
    article_text = {article: '\0'.join(texts) for article, texts in by_article.items()}
    allowed = set(allowed_qids) if allowed_qids is not None else None
    seen, patterns, pools = set(), {}, []
    for bundle in bundles:
        qid = bundle['qid']
        if (type(qid) is not int or not 0 <= qid < len(queries) or qid in seen
                or (allowed is not None and qid not in allowed)):
            raise ValueError(f'Invalid, duplicate or out-of-fold pair-construction qid {qid}')
        seen.add(qid)
        question = queries[qid]
        texts, lists = bundle['texts'], bundle['lists']
        if (not texts or texts[0] != question['query'] or len(lists) != len(texts)
                or any(len(ids) != len(set(ids)) for ids in lists)):
            raise ValueError(f'Malformed candidate lists for qid {qid}')
        eligible = set(chain.from_iterable(lists))
        if any(type(cid) is not int or not 0 <= cid < len(chunks) for cid in eligible):
            raise ValueError(f'Invalid candidate chunk ID for qid {qid}')
        evidence = question['evidence_list']
        facts = [normalized_support(row['fact']) for row in evidence]
        if not facts or any(not fact or '\0' in fact for fact in facts):
            raise ValueError(f'Question {qid} has malformed gold supports')
        hits = {cid: {i for i, fact in enumerate(facts) if fact in chunks_norm[cid]} for cid in eligible}
        owners = fact_owners(evidence, lists, texts, hits, patterns)
        labeled_articles = set().union(*(by_title[row['title']] for row in evidence))
        candidate_articles = {article_by_chunk[cid] for cid in eligible}
        blocked_articles = labeled_articles | {
            article for article in candidate_articles if any(fact in article_text[article] for fact in facts)
        }
        for slot, (text, ids) in enumerate(zip(texts, lists, strict=True)):
            owned = set(range(len(facts))) if slot == 0 else {i for i, owner in enumerate(owners) if owner == slot}
            positives = [cid for cid in ids if hits[cid] & owned]
            negatives = [cid for cid in ids if not hits[cid] and article_by_chunk[cid] not in blocked_articles]
            pools.append({'qid': qid, 'query': text, 'list_index': slot, 'positives': positives,
                          'negatives': negatives, 'eligible_fact_indices': sorted(owned)})
    return pools


def needed_base_pairs(pools):
    """Only lists with positive and negative candidates need base scores."""
    seen = set()
    for pool in pools:
        if not pool['positives'] or not pool['negatives']:
            continue
        for cid in chain(pool['positives'], pool['negatives']):
            key = pool['query'], cid
            if key not in seen:
                seen.add(key)
                yield key


def build_groups(pools, logits, seed=13):
    """Select fixed five-score groups, keeping negative IDs unique when feasible."""
    rng = random.Random(seed)
    groups = []
    counts = Counter(dict.fromkeys(('lists', 'lists_without_positives', 'lists_without_negatives', 'skipped_lists',
                                   'usable_lists', 'groups_with_repeated_negatives'), 0))
    questions, qids, groups_by_list = set(), set(), Counter()

    def score(text, cid):
        value = float(logits[text, cid])
        if not math.isfinite(value):
            raise ValueError(f'Invalid base-reranker score for candidate {cid}')
        return value

    for pool in pools:
        text, positives, negatives = pool['query'], pool['positives'], pool['negatives']
        questions.add(pool['qid'])
        counts['lists'] += 1
        counts['lists_without_positives'] += not positives
        counts['lists_without_negatives'] += not negatives
        if not positives or not negatives:
            counts['skipped_lists'] += 1
            continue
        counts['usable_lists'] += 1
        negative_scores = {cid: score(text, cid) for cid in negatives}
        ranked = sorted(negatives, key=lambda cid: -negative_scores[cid])
        hard = list(islice(cycle(ranked), HARD_NEGATIVES))
        available = [cid for cid in negatives if cid not in hard]
        for positive in positives:
            selected = [*hard, *[rng.choice(available or negatives) for _ in range(RANDOM_NEGATIVES)]]
            references = [score(text, positive), *(negative_scores[cid] for cid in selected)]
            groups.append({'qid': pool['qid'], 'query': text, 'list_index': pool['list_index'],
                           'positive': positive, 'negatives': selected, 'references': references})
            counts['groups_with_repeated_negatives'] += len(selected) != len(set(selected))
            groups_by_list[pool['list_index']] += 1
            qids.add(pool['qid'])
    return groups, {
        **counts, 'groups': len(groups), 'questions_with_groups': len(qids),
        'question_count': len(questions),
        'hard_negative_draws': HARD_NEGATIVES * len(groups), 'random_negative_draws': RANDOM_NEGATIVES * len(groups),
        'groups_by_list_index': dict(sorted(groups_by_list.items())), 'random_seed': seed,
        'negative_shortage_policy': 'Use distinct negatives when four exist. Otherwise cycle the descending hard '
                                    'ranks to three, then draw from all negatives when none are unused.',
    }
