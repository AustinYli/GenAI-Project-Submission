"""Generate Stage 1 training and validation splits with the frozen fold adapter."""

import argparse
from pathlib import Path
from time import perf_counter

from stage0_builder import CV, OUT, StageLists
from common.data import load_json, load_queries
from hybrid_claims.llm_generate import write_json
from hybrid_claims.split_training_cv_metrics import gold_articles, validate_folds
from hybrid_claims.split_training_generation import run_generation


FOLDS = ('fold_1', 'fold_2')


def prepare_fold(name, split):
    fold = OUT / name
    output = fold / 'training_candidates.json'
    if output.exists():
        archive = load_json(output)
        if any([row['qid'] for row in archive[part]] != split[part] for part in ('train', 'heldout')):
            raise ValueError(f'Existing candidate artifact disagrees with {name} partition')
        return
    source = CV / name / '3b_few'
    selection = load_json(source / 'selection.json')['selected']
    adapter = Path(selection['path']).resolve()
    if selection['precision'] != 'nf4' or not adapter.is_relative_to(source.resolve()):
        raise ValueError(f'Invalid selected few-shot adapter for {name}')
    qids = split['train'] + split['heldout']
    if set(qids) & set(split['test']):
        raise ValueError('Test IDs in the requested generation pool')
    started = perf_counter()
    raw_path = fold / 'stage1_few_dpo_train_heldout.json'
    raw = run_generation('3b', 'few', qids, raw_path, adapter=adapter, base_precision='nf4')
    generation_wall = perf_counter() - started
    if set(raw) != set(qids) or any(len(texts) != 1 for texts in raw.values()):
        raise ValueError('Expected one greedy completion per train or held-out question')
    timing = load_json(raw_path)['rows']
    started = perf_counter()
    with StageLists() as builder:
        bundles = builder.build_many((qid, raw[qid][0]) for qid in qids)
    candidate_wall = perf_counter() - started
    by_qid = {row['qid']: {**row, 'split_seconds': timing[str(row['qid'])]['seconds']} for row in bundles}
    write_json(output, {'fold': name, 'splitter_adapter': str(adapter),
                        'train': [by_qid[qid] for qid in split['train']],
                        'heldout': [by_qid[qid] for qid in split['heldout']],
                        'generation_job_wall_seconds': generation_wall,
                        'generation_batch_seconds': sum(row['seconds'] for row in timing.values()),
                        'candidate_job_wall_seconds': candidate_wall})
    print(f'Saved {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=FOLDS)
    args = parser.parse_args()
    splits = validate_folds(load_json(CV / 'folds.json'), gold_articles(load_queries()))
    for fold_name in (args.fold,) if args.fold else FOLDS:
        prepare_fold(fold_name, splits[fold_name])
