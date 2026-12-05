"""Audit the best possible two-fold balance with disjoint gold articles."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

from common.data import is_answerable, load_corpus, load_json, load_queries


def article_components(articles_by_question):
    questions_by_article = defaultdict(list)
    for qid, articles in articles_by_question.items():
        for article in articles:
            questions_by_article[article].append(qid)

    remaining = set(articles_by_question)
    visited_articles = set()
    components = []
    for start in sorted(articles_by_question):
        if start not in remaining:
            continue
        remaining.remove(start)
        stack = [start]
        component = []
        while stack:
            qid = stack.pop()
            component.append(qid)
            for article in articles_by_question[qid] - visited_articles:
                visited_articles.add(article)
                for neighbor in questions_by_article[article]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=lambda component: (-len(component), component[0]))


def main():
    queries = {q['qid']: q for q in load_queries() if is_answerable(q)}
    corpus = load_corpus()
    article_urls = {article['title']: article['url'] for article in corpus}
    if len(corpus) != len(article_urls) or len(corpus) != len(set(article_urls.values())):
        raise ValueError('Expected a unique corpus URL and title for each article')
    for query in queries.values():
        for fact in query['evidence_list']:
            if article_urls[fact['title']] != fact['url']:
                raise ValueError(f'Gold article does not match corpus in question {query["qid"]}')

    demos = load_json(OUT.parent / 'examples.json')['examples']
    demo_ids = sorted(map(int, demos))
    if len(queries) != 2255 or len(demos) != 4 or not set(demo_ids) <= queries.keys():
        raise ValueError('Unexpected benchmark count or demonstration IDs')
    if any(demos[str(qid)]['question'] != queries[qid]['query'] for qid in demo_ids):
        raise ValueError('Demonstration text does not match benchmark')
    articles = {qid: {item['url'] for item in q['evidence_list']} for qid, q in queries.items()}
    eligible = {qid: ids for qid, ids in articles.items() if qid not in demo_ids}
    components = article_components(eligible)
    with_demos = [sorted(set(group) - set(demo_ids)) for group in article_components(articles)]
    with_demos = sorted((group for group in with_demos if group), key=lambda group: (-len(group), group[0]))
    if not len(components[0]) > len(eligible) / 2:
        raise ValueError('A single majority component no longer establishes the balance bound')

    # Every legal fold must contain the whole majority component or none of it.
    # Assigning all the other components to the opposite fold attains the bound.
    candidate = [components[0], sorted(qid for group in components[1:] for qid in group)]
    article_sets = [set().union(*(articles[qid] for qid in fold)) for fold in candidate]
    if article_sets[0] & article_sets[1] or set(candidate[0]) | set(candidate[1]) != eligible.keys():
        raise ValueError('Closest article-disjoint assignment failed validation')
    demo_articles = set().union(*(articles[qid] for qid in demo_ids))

    def fold_info(ids, gold_articles):
        return {
            'n': len(ids),
            'type_counts': dict(sorted(Counter(queries[qid]['question_type'] for qid in ids).items())),
            'gold_articles': len(gold_articles),
            'demo_article_matches': len(gold_articles & demo_articles),
            'questions_with_demo_article': sum(bool(articles[qid] & demo_articles) for qid in ids),
            'qids': ids,
        }

    audit = {
        'status': 'balanced_article_disjoint_split_infeasible',
        'article_key': 'Exact corpus URL with title and URL correspondence verified on every gold fact',
        'benchmark_answerable': len(queries),
        'excluded_demo_qids': demo_ids,
        'eligible_questions': len(eligible),
        'components': len(components),
        'component_sizes': [len(group) for group in components],
        'removing_demos_changes_remaining_components': with_demos != components,
        'closest_article_disjoint_assignment': {
            'used_for_training_or_evaluation': False,
            'shared_gold_articles': len(article_sets[0] & article_sets[1]),
            'folds': [fold_info(ids, keys) for ids, keys in zip(candidate, article_sets, strict=True)],
        },
    }
    (OUT / 'fold_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    print(f'{len(eligible):,} eligible questions in {len(components)} connected components.')
    for fold in audit['closest_article_disjoint_assignment']['folds']:
        print({key: value for key, value in fold.items() if key != 'qids'})


if __name__ == '__main__':
    main()
