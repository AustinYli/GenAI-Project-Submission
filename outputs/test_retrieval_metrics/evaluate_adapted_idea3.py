"""Score the saved four-vector adaptations on the original held-out test fold."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'hf'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import numpy as np
import torch

from common.bge import DenseIndex
from common.data import is_answerable, load_chunks, load_json, load_queries, split_queries
from common.metrics import _norm
from idea3_multivector.adapt import from_checkpoint
from idea3_multivector.evaluate import DEPTH, rank_queries, retrieval_heads, summarize
from idea3_multivector.model import QuestionEncoder
from idea3_multivector.train import MODEL
from replicate.main import chunk_cache_path


ARCHIVE = ROOT / 'outputs' / 'idea3_adapted'
CHECKPOINT = ARCHIVE / 'adapted_encoders.pt'
OUTPUT = Path(__file__).with_name('adapted_idea3.json')
METRICS = ('Hits@10', 'MRR@10', 'MAP@10', 'Hits@4', 'complete@10', 'recall@10')


def scored_rows(heads, encoder, index, queries, chunks, qids):
    selected, candidates, _ = rank_queries(heads, encoder, index, queries, chunks, qids, False, 32)
    for name in heads:
        for qid in qids:
            ids = selected[10][name][qid]
            articles = [chunks[cid]['article_id'] for cid in ids]
            if len(ids) != 10 or len(set(ids)) != 10 or max(map(articles.count, articles)) > 2:
                raise ValueError(f'Invalid capped ranking for {name}, question {qid}')
    summary = summarize({'fold': qids}, queries, chunks, selected, candidates)
    return [row for row in summary['fold']['10']['table'] if row['system'] in heads]


def main():
    queries, chunks = load_queries(), load_chunks()
    dev, test = ([qid for qid in fold if is_answerable(queries[qid])] for fold in split_queries(queries))
    manifest = load_json(ARCHIVE / 'split.json')
    train = set(manifest['train_qids'])
    validation = manifest['validation_qids']
    if (len(dev), len(test), len(train), len(validation)) != (681, 1574, 511, 170):
        raise ValueError('Unexpected fold size')
    if train.intersection(validation) or train.union(validation) != set(dev) or train.intersection(test):
        raise ValueError('Unexpected overlap between the adaptation and evaluation folds')

    device = 'cuda'
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if ckpt['model'] != MODEL:
        raise ValueError('The checkpoint must match the fixed BGE passage index')
    heads = {}
    for arm, state in ckpt['states'].items():
        models = from_checkpoint({'config': ckpt['config'], 'states': state}, device)
        for model in models.values():
            model.eval()
        heads.update(retrieval_heads(models, f' ({arm})'))
    if len(heads) != 4:
        raise ValueError('Expected two heads for each of the two adaptation arms')
    encoder = QuestionEncoder(MODEL, device=device, dtype='fp32')
    index = DenseIndex(np.load(chunk_cache_path(MODEL, 'fp32'), mmap_mode='c'), device=device)

    original = load_json(ARCHIVE / 'validation.json')['results']['10']['table']
    original_by_name = {row['system']: row for row in original}
    replayed = scored_rows(heads, encoder, index, queries, chunks, validation)
    for row in replayed:
        for metric in METRICS:
            if abs(row[metric] - original_by_name[row['system']][metric]) > 1e-12:
                raise ValueError(f'Validation replay differs for {row["system"]}, {metric}')

    table = scored_rows(heads, encoder, index, queries, chunks, test)
    test_facts = [frozenset(_norm(e['fact']).casefold() for e in queries[q]['evidence_list']) for q in test]
    train_facts = {frozenset(_norm(e['fact']).casefold() for e in queries[q]['evidence_list']) for q in train}
    report = {
        'checkpoint': str(CHECKPOINT.relative_to(ROOT)),
        'split': 'MultiHop-RAG answerable seed 13 test',
        'test_qids': test,
        'overlap_audit': {
            'adaptation_train_questions': len(train),
            'adaptation_validation_questions': len(validation),
            'test_qids_in_adaptation_train': len(train.intersection(test)),
            'test_queries_with_same_normalized_fact_set_as_training_query': sum(q in train_facts for q in test_facts),
        },
        'retrieval': {'model': MODEL, 'dtype': 'fp32', 'device': device, 'query_batch_size': 32,
                      'head_fusion': 'max cosine', 'candidate_depth': DEPTH, 'max_per_article': 2,
                      'mask_outlets': False, 'K': 10},
        'validation_replay': {'n': len(validation), 'metrics_matched': METRICS},
        'test': table,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for row in table:
        print(row['system'], *(f'{row[key]:.4f}' for key in METRICS))
    print(f'Saved {OUTPUT}')


if __name__ == '__main__':
    main()
