"""Score GRPO completions using the frozen matched-list system A reward."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import sqlite3
import sys
from time import perf_counter


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
STAGED = ROOT / 'outputs' / 'reranker' / 'staged'
RANKAWARE = OUT.parent / 'rankaware'
CV = OUT.parent / 'cv'
sys.path[:0] = [str(STAGED), str(ROOT)]

from common.data import load_json, load_queries
from common.metrics import facts_found
from hybrid_claims.llm_compare import valid_lines
from hybrid_claims.llm_generate import DESIGN, write_json
from hybrid_claims.split_training_dpo import verified_cv_fold
from hybrid_claims.split_training_generation import demo_messages
from hybrid_claims.split_training_preferences import TEMPERATURE, TOP_P
from hybrid_claims.split_training_retrieval import Retrieval
from stage0_builder import CAP, select


K = 10
SEED = 13
FOLDS = ('fold_1', 'fold_2')
ARCHIVE_SIZE = 200
DRAWS = 8
EQUIVALENCE = OUT / 'reward_equivalence.json'


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


class MatchedRetrieval(Retrieval):
    def __init__(self, *, require_cached=False):
        self.require_cached = require_cached
        self.gpu_seconds = 0.0
        super().__init__(backend='bge', device='cuda', out_dir=OUT / 'retrieval')
        archive = RANKAWARE / 'retrieval' / f'rankings_{self.corpus_key}.sqlite3'
        if not self.cache.db.execute('SELECT EXISTS(SELECT 1 FROM rankings)').fetchone()[0]:
            with closing(sqlite3.connect(archive.resolve().as_uri() + '?mode=ro', uri=True)) as source:
                source.backup(self.cache.db)
        self.archive = archive

    def _index_model(self):
        if self.require_cached:
            raise ValueError('CPU equivalence check encountered a missing dense retrieval result')
        if self._index is not None:
            return self._index
        began = perf_counter()
        index = super()._index_model()
        self.gpu_seconds += perf_counter() - began
        search = index.search

        def timed_search(*args, **kwargs):
            began = perf_counter()
            result = search(*args, **kwargs)
            self.gpu_seconds += perf_counter() - began
            return result

        index.search = timed_search
        return index

    def _query_vectors(self, texts):
        if self.require_cached:
            raise ValueError('CPU equivalence check encountered a missing dense query')
        began = perf_counter()
        vectors = super()._query_vectors(texts)
        self.gpu_seconds += perf_counter() - began
        return vectors

    def close(self):
        if self._index is not None:
            del self._index.search
        super().close()


def validated_ids(qids):
    qids = list(qids)
    if len(qids) != len(set(qids)) or any(type(qid) is not int or qid < 0 for qid in qids):
        raise ValueError('Expected distinct integer question IDs')
    return qids


class GRPOReward:
    """Keep retrieval prepared across updates and score one batch of active groups."""

    def __init__(self, train_qids, heldout_qids, *, test_qids=(), require_cached=False, optimized=True):
        train, heldout, test = map(validated_ids, (train_qids, heldout_qids, test_qids))
        self.train = set(train)
        self.heldout = set(heldout)
        if not train or self.train & self.heldout or (self.train | self.heldout) & set(test):
            raise ValueError('Training, held-out and test IDs must be disjoint with a nonempty train pool')
        self.prepare_qids = train + heldout
        self.require_cached = require_cached
        self.optimized = optimized
        self.active = False
        self.retrieval = None

    def __enter__(self):
        self.active = True
        if not self.optimized:
            return self
        retrieval = MatchedRetrieval(require_cached=self.require_cached)
        try:
            retrieval.prepare(self.prepare_qids)
        except BaseException:
            retrieval.close()
            raise
        self.retrieval = retrieval
        return self

    def __exit__(self, *exc):
        if self.retrieval is not None:
            self.retrieval.close()
        self.retrieval = None
        self.active = False

    def score_gold_count(self, qids, completions):
        """Score eight raw, current-policy completions per training question."""
        return self._score(qids, completions, allowed=self.train, draws=DRAWS)

    def score_greedy(self, qids, completions):
        """Use the same reward and invalid-output rule for one split per question."""
        groups = ([text] for text in completions)
        return [group[0] for group in self._score(qids, groups, allowed=self.train | self.heldout, draws=1)]

    def _score(self, qids, completions, *, allowed, draws, archived=False):
        if not self.active:
            raise RuntimeError('Open GRPOReward before requesting rewards')
        qids, completions = validated_ids(qids), list(completions)
        if (len(qids) != len(completions) or not set(qids) <= allowed
                or any(not isinstance(group, (list, tuple)) or len(group) != draws
                       or any(not isinstance(text, str) for text in group) for group in completions)):
            raise ValueError(f'Expected {draws} completions for each allowed question ID')
        if self.optimized:
            return self._score_prepared(qids, completions, archived)
        rows = []
        for qid, completions_for_question in zip(qids, completions, strict=True):
            with MatchedRetrieval(require_cached=self.require_cached) as retrieval:
                retrieval.prepare([qid])
                self.retrieval = retrieval
                try:
                    rows.extend(self._score_prepared([qid], [completions_for_question], archived))
                finally:
                    self.retrieval = None
        return rows

    def _score_prepared(self, qids, completions, archived):
        retrieval = self.retrieval
        parsed = []
        for qid, group in zip(qids, completions, strict=True):
            valid = [valid_lines(text) for text in group]
            fallback = retrieval._rule_claims(qid) if archived and not all(valid) else []
            parsed.append([(lines or fallback, not lines) for lines in valid])
        ranked = retrieval._claim_lists((text for group in parsed for lines, _ in group for text in lines), True)
        results = []
        for qid, group in zip(qids, parsed, strict=True):
            items = []
            for lines, invalid in group:
                ids = []
                if lines or archived:
                    bundle = {'qid': qid, 'texts': [retrieval.queries[qid]['query'], *lines],
                              'lists': [retrieval.whole[qid], *(ranked[text] for text in lines)],
                              'backfill': retrieval.backfill.get(qid, [])}
                    ids, _ = select(self, bundle, 'A', True, k=K)
                    if (len(ids) != K or len(set(ids)) != K or any(not 0 <= cid < len(retrieval.chunks) for cid in ids)
                            or max(Counter(retrieval.chunks[cid]['article_id'] for cid in ids).values()) > CAP):
                        raise ValueError(f'Reward context violated its exact budget or article cap for qid {qid}')
                flags = facts_found([retrieval.chunks[cid]['text'] for cid in ids], retrieval._gold[qid], K)
                if not flags:
                    raise ValueError(f'No labeled evidence for reward qid {qid}')
                items.append({'qid': qid, 'reward': sum(flags), 'invalid': invalid, 'subquestions': lines,
                              'ids@10': ids, 'complete@10': int(all(flags)), 'recall@10': sum(flags) / len(flags)})
            results.append(items)
        return results


def archived_draws(fold, train, queries, sampled):
    arm = CV / fold / '3b_few'
    raw_path, score_path = arm / 'samples8.json', arm / 'scores8.json'
    samples, scores = load_json(raw_path), load_json(score_path)
    sample_hash = digest(raw_path)
    expected = {'model': '3b', 'prompt': 'few', 'examples': demo_messages(), 'instruction': DESIGN['decomp']['prompt'],
                'qids': sorted(train, key=lambda qid: (len(queries[qid]['query']), qid)), 'n': DRAWS,
                'temperature': TEMPERATURE, 'top_p': TOP_P, 'max_new_tokens': DESIGN['decomp']['max_new_tokens'],
                'adapter': None, 'base_precision': 'nf4'}
    key = sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
    if (samples['settings'] != expected or samples['key'] != key or scores['samples_sha256'] != sample_hash
            or set(samples['rows']) != set(map(str, train)) or set(scores['scores']) != set(map(str, train))):
        raise ValueError(f'Archived few-shot samples do not match the frozen {fold} training pool')
    raw, expected = ([samples['rows'][str(qid)]['texts'] for qid in sampled],
                     [scores['scores'][str(qid)] for qid in sampled])
    return raw, expected, {'samples_sha256': sample_hash, 'scores_sha256': digest(score_path)}


def run_archive_equivalence():
    manifest_path = CV / 'folds.json'
    manifest, queries = load_json(manifest_path), load_queries()
    rng = random.Random(SEED)
    results = {}
    for fold in FOLDS:
        part = verified_cv_fold(manifest, fold, queries)
        selected = sorted(rng.sample(sorted(part['train']), ARCHIVE_SIZE))
        raw, expected, provenance = archived_draws(fold, part['train'], queries, selected)
        with GRPOReward(part['train'], part['heldout'], test_qids=part['test'], require_cached=True) as reward:
            actual = reward._score(selected, raw, allowed=reward.train, draws=DRAWS, archived=True)
            source = reward.retrieval.archive
        checked = fallback = 0
        for qid, found, old in zip(selected, actual, expected, strict=True):
            for index, (new, baseline) in enumerate(zip(found, old, strict=True)):
                if (new['qid'] != qid or baseline['qid'] != qid or new['invalid'] != baseline['fallback']
                        or any(new[key] != baseline[key] for key in ('subquestions', 'ids@10', 'complete@10', 'recall@10'))):
                    raise ValueError(f'Persistent reward differs for {fold} qid {qid}, draw {index}')
                checked += 1
                fallback += int(new['invalid'])
        if checked != len(selected) * DRAWS:
            raise ValueError('Archived reward check missed questions or draws')
        results[fold] = {'qids': selected, 'draws_matched': checked, 'archived_fallbacks_matched': fallback,
                         'prepared_train': len(part['train']), 'prepared_heldout': len(part['heldout']), **provenance}
        print(f'{fold} matched all {checked:,} archived few-shot draws at exact top ten', flush=True)
    return {'passed': True, 'status': 'pass', 'gpu_seconds': 0.0, 'seed': SEED, 'questions_per_fold': ARCHIVE_SIZE,
            'total_draws_matched': sum(row['draws_matched'] for row in results.values()), 'folds': results,
            'fold_manifest_sha256': digest(manifest_path),
            'retrieval_source': source.relative_to(ROOT).as_posix(), 'retrieval_source_sha256': digest(source),
            'archived_check_rule': 'Archived invalid draws use the historical rule fallback for exact replay only.',
            'grpo_reward_rule': 'Invalid outputs receive zero and no retrieval; valid outputs count covered gold facts.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-archive', required=True, action='store_true')
    parser.parse_args()
    data = run_archive_equivalence()
    if EQUIVALENCE.is_file():
        if load_json(EQUIVALENCE) != data:
            raise ValueError('Existing equivalence report does not match the current regression')
    else:
        write_json(EQUIVALENCE, data)
    print(f'Saved {EQUIVALENCE}', flush=True)


if __name__ == '__main__':
    main()
