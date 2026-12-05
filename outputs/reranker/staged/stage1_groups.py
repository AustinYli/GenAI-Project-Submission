"""Create reranker preference groups for one fold's training partition."""

import argparse

from stage0_builder import CV, OUT
from stage1_pairs import build_groups, needed_base_pairs, pair_pools
from stage_logits import score_pairs
from common.data import load_chunks, load_json, load_queries
from hybrid_claims.llm_generate import write_json


def prepare_groups(fold):
    directory = OUT / fold
    split = load_json(CV / 'folds.json')['folds'][fold]
    data = load_json(directory / 'training_candidates.json')
    allowed = set(split['train'])
    holdout, test = set(split['heldout']), set(split['test'])
    if ([row['qid'] for row in data['train']] != split['train']
            or [row['qid'] for row in data['heldout']] != split['heldout']
            or allowed & (holdout | test) or holdout & test or 'test_qids' in data):
        raise ValueError(f'Training data are not isolated from validation and test for {fold}')
    output = directory / 'groups.json'
    if output.exists():
        cached = load_json(output)
        if any(row['qid'] not in allowed for row in cached['groups']):
            raise ValueError(f'Saved groups include non-training questions for {fold}')
        return
    queries, chunks = load_queries(), load_chunks()
    pools = pair_pools(data['train'], chunks, queries, allowed_qids=allowed)
    scores, runtime = score_pairs(needed_base_pairs(pools), chunks)
    groups, counts = build_groups(pools, {key: value[0] for key, value in scores.items()})
    if not groups or any(group['qid'] not in allowed for group in groups):
        raise ValueError(f'Expected valid training groups for {fold}')
    write_json(output, {'fold': fold, 'train_qids': sorted(allowed), 'counts': counts,
                        'cache_runtime': runtime, 'groups': groups})
    print(f'{fold}: {len(groups):,} groups, {4 * len(groups):,} preference pairs', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=('fold_1', 'fold_2'), required=True)
    prepare_groups(parser.parse_args().fold)
