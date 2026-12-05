"""Verify the frozen retrieval contexts and choose the stratified reader sample."""

from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
import random
import sys


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
RERANKER = ROOT / 'outputs' / 'reranker'
STAGED = RERANKER / 'staged'
RANKAWARE = RERANKER / 'rankaware'
TRAINING = ROOT / 'outputs' / 'split_training' / 'rankaware'
FOLDS = ROOT / 'outputs' / 'split_training' / 'cv' / 'folds.json'
sys.path[:0] = [str(ROOT), str(RANKAWARE), str(STAGED)]

from common.data import gold_facts, is_answerable, load_chunks, load_json, load_queries, split_queries
from common.metrics import _norm
from common.paths import CHUNKS_JSONL, QUERIES_JSON
from hybrid_claims.llm_generate import write_json


BGE = ROOT / 'cache' / 'dense_ranking_BAAI__bge-large-en-v1.5_fp32.json'
BGE_EXPORT = ROOT / 'outputs' / 'replicate' / 'bge-large-en-v1.5_retrieval_test.json'
SEED = 13
SAMPLE_SIZE = 600
CUTS = (10, 6)
SYSTEMS = ('no_context', 'bge', 'rules', 'final', 'gold')
FOLD_NAMES = ('fold_1', 'fold_2')
CHUNK_FIELDS = ('id', 'article_id', 'title', 'source', 'published_at', 'text')


def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def provenance(path):
    return {'path': Path(path).relative_to(ROOT).as_posix(), 'sha256': digest(path)}


def sample_stratified(qids, queries, fold_by_id, n, seed=SEED):
    """Allocate whole sample slots by largest remainder, then draw within cells."""
    if not 0 < n <= len(qids) or len(set(qids)) != len(qids):
        raise ValueError('A stratified sample needs unique population IDs and a feasible size')
    strata = defaultdict(list)
    for qid in qids:
        strata[fold_by_id[qid], queries[qid]['question_type']].append(qid)
    size = len(qids)
    quotas = {key: n * len(ids) // size for key, ids in strata.items()}
    remainder_order = sorted(strata, key=lambda key: (-(n * len(strata[key]) % size), key))
    for key in remainder_order[:n - sum(quotas.values())]:
        quotas[key] += 1

    rng = random.Random(seed)
    cells = []
    for (fold, kind), ids in sorted(strata.items()):
        drawn = sorted(rng.sample(sorted(ids), quotas[fold, kind]))
        cells.append({'fold': fold, 'question_type': kind, 'population': len(ids), 'sampled': len(drawn), 'qids': drawn})
    sampled = sorted(q for cell in cells for q in cell['qids'])
    if len(sampled) != n or len(set(sampled)) != n:
        raise ValueError('Sample size or uniqueness changed in stratified allocation')
    return {'seed': seed, 'n': n, 'qids': sampled, 'strata': cells}


def gold_chunk_index(facts, normalized_chunks):
    """Find the first chunk ID for each full support string after normalization."""
    width = 16
    needles = set(facts)
    if '' in needles:
        raise ValueError('An empty gold fact would match every chunk')
    anchors = defaultdict(list)
    short = {fact for fact in needles if len(fact) < width}
    for fact in needles - short:
        anchors[fact[:width]].append(fact)
    found = {}
    for cid, text in enumerate(normalized_chunks):
        for fact in tuple(short):
            if fact in text:
                found[fact] = cid
                short.remove(fact)
        if anchors:
            for start in range(len(text) - width + 1):
                anchor = text[start:start + width]
                match = anchors.get(anchor)
                if match is None:
                    continue
                remaining = []
                for fact in match:
                    if text.startswith(fact, start):
                        found[fact] = cid
                    else:
                        remaining.append(fact)
                if remaining:
                    anchors[anchor] = remaining
                else:
                    del anchors[anchor]
        if not anchors and not short:
            break
    return found


def make_gold_context(facts, first_chunks, bge_rank, normalized_chunks, k=10):
    picked = list(dict.fromkeys(first_chunks[fact] for fact in facts if fact in first_chunks))
    if len(picked) > k:
        raise ValueError('The context budget cannot fit the distinct gold chunks')
    for cid in bge_rank:
        if len(picked) == k:
            break
        if cid not in picked and not any(fact in normalized_chunks[cid] for fact in facts):
            picked.append(cid)
    if len(picked) != k:
        raise ValueError('The saved BGE depth cannot supply enough non-gold padding')
    return picked


def cohort_coverage(qids, contexts, facts_by_qid, normalized_chunks):
    coverage = {}
    for name in SYSTEMS:
        record = {'n': len(qids)}
        for k in CUTS:
            complete = 0
            for qid in qids:
                available = [normalized_chunks[cid] for cid in contexts[qid][name][:k]]
                complete += all(any(fact in text for text in available) for fact in facts_by_qid[qid])
            record[f'complete_count@{k}'] = complete
            record[f'complete@{k}'] = complete / len(qids)
        coverage[name] = record
    return coverage


def load_bge(queries, chunks, pooled):
    cache, export = load_json(BGE), load_json(BGE_EXPORT)
    ranks = cache['ids']
    if (cache['model'] != 'BAAI/bge-large-en-v1.5' or cache['dtype'] != 'fp32'
            or len(ranks) != len(queries) or len(export) != len(queries)):
        raise ValueError('The unmasked exact BGE cache does not match the benchmark')
    for qid in pooled:
        ids = ranks[qid]
        if len(ids) != 100 or len(set(ids)) != 100 or not all(type(i) is int and 0 <= i < len(chunks) for i in ids):
            raise ValueError(f'Unexpected BGE ranking for qid {qid}')
        archived = export[qid]
        if archived['query'] != queries[qid]['query'] or [chunk['text'] for chunk in archived['retrieval_list']] != [
            chunks[cid]['text'] for cid in ids[:10]
        ]:
            raise ValueError(f'BGE cache differs from the published dense export for qid {qid}')
    return ranks


def learned_contexts(manifest, folds, queries, chunks):
    from evaluate import selected_checkpoints
    from evaluate_rankaware import frozen_generations

    generations, generation_hashes = frozen_generations(folds)
    qids = manifest['eligible_qids']
    if sorted(generations['new_few_dpo']) != qids:
        raise ValueError('The rank-aware few-shot test generations do not cover the full cohort')
    checkpoints = selected_checkpoints(folds)
    folds_hash = digest(FOLDS)
    candidates = {'rules': digest(STAGED / 'stage0_matched_candidates.json'),
                  'final': digest(RANKAWARE / 'rankaware_candidates.json')}
    before = STAGED / 'STAGE3_REPORT.md'
    sources = {system: {} for system in ('rules', 'final')}
    rankings = {system: {} for system in sources}
    for fold in FOLD_NAMES:
        expected = folds[fold]['test']
        train, dev = (set(folds[fold][part]) for part in ('train', 'heldout'))
        ckpt = checkpoints[fold, 'dpo']
        trial_path = ckpt['path'].parent / 'trial.json'
        trial = load_json(trial_path)
        picked_ids = set(trial['training_qids'])
        if (trial['fold'] != fold or trial['folds_sha256'] != folds_hash or not trial['complete']
                or not picked_ids or not picked_ids <= train or picked_ids & (set(expected) | dev)):
            raise ValueError(f'DPO reranker for {fold} does not have disjoint training provenance')
        references = {'rules': ('rules', STAGED / 'stage4_rankings'),
                      'final': ('new_few_dpo', RANKAWARE / 'rankaware_rankings')}
        for system, (label, directory) in references.items():
            path = directory / f'dpo_{label}_C_{fold}.json'
            artifact = load_json(path)
            design, rows = artifact['design'], artifact['rows']
            required = {'fold': fold, 'system': label, 'reranker': 'dpo', 'mode': 'C', 'cap': 2,
                        'cutoffs': list(CUTS), 'folds_sha256': folds_hash, 'candidate_sha256': candidates[system],
                        'question_ids': expected, **ckpt['metadata']}
            if system == 'rules':
                required['preceding_report'] = {'name': before.name, 'sha256': digest(before)}
            if any(design[key] != value for key, value in required.items()) or [r['qid'] for r in rows] != expected:
                raise ValueError(f'Saved ranking disagrees with the fold-local model or question set at {path}')
            for row in rows:
                qid = row['qid']
                ranks = row['budgets']['topup']
                ids = ranks['ids@10']
                if (qid in rankings[system] or row['question_type'] != queries[qid]['question_type']
                        or len(ids) != 10 or len(set(ids)) != 10 or ranks['ids@6'] != ids[:6]
                        or any(type(i) is not int or not 0 <= i < len(chunks) for i in ids)
                        or max(Counter(chunks[cid]['article_id'] for cid in ids).values()) > 2):
                    raise ValueError(f'Invalid learned context for {system}/{fold}, qid {qid}')
                rankings[system][qid] = ids
            sources[system][fold] = {'rankings': provenance(path), 'reranker_trial': provenance(trial_path),
                                     **ckpt['metadata']}
    if any(sorted(results) != qids for results in rankings.values()):
        raise ValueError('The learned rankings do not each cover every eligible question exactly once')
    few_hashes = {path: sha for path, sha in generation_hashes.items() if '/3b_few/' in path}
    return rankings, sources, few_hashes


def verify_full_metrics(coverage, rankaware):
    for system, expected in [('rules', (0.4789, 0.4358)), ('final', (0.4944, 0.4576))]:
        if tuple(round(coverage['pooled'][system][f'complete@{k}'], 4) for k in CUTS) != expected:
            raise ValueError(f'Pooled {system} does not reproduce the requested complete@K values')
        key = 'dpo/rules/C/topup' if system == 'rules' else 'dpo/new_few_dpo/C/topup'
        for cohort, source in [('pooled', 'cv_eligible'), ('fixed_test', 'seed13_test')]:
            reference = rankaware['results'][source]['systems'][key]['metrics']
            if any(abs(coverage[cohort][system][f'complete@{k}'] - reference[f'complete@{k}']) > 1e-12 for k in CUTS):
                raise ValueError(f'{cohort} {system} coverage differs from the rank-aware report')
    if round(coverage['fixed_test']['bge']['complete@10'], 4) != 0.0807:
        raise ValueError('The saved BGE rankings do not reproduce the requested 0.0807 baseline')


def save_once(path, data):
    if path.exists():
        if load_json(path) != data:
            raise ValueError(f'Existing reader inputs differ at {path}')
    else:
        write_json(path, data)


def build_contexts():
    from hybrid_claims.split_training_cv_metrics import gold_articles, validate_folds

    queries, chunks = load_queries(), load_chunks()
    if len(chunks) != 42065 or any(chunk['id'] != cid for cid, chunk in enumerate(chunks)):
        raise ValueError('Gold context matching requires the canonical dense chunk IDs')
    manifest = load_json(FOLDS)
    folds = validate_folds(manifest, gold_articles(queries))
    pooled = manifest['eligible_qids']
    fold_by_id = {qid: fold for fold in FOLD_NAMES for qid in folds[fold]['test']}
    fixed = [qid for qid in split_queries(queries, seed=SEED)[1] if is_answerable(queries[qid])]
    if len(pooled) != 2251 or len(fixed) != 1574 or sorted(fold_by_id) != pooled or not set(fixed) <= set(pooled):
        raise ValueError('The reader requires the frozen pooled and seed-13 test populations')

    bge = load_bge(queries, chunks, pooled)
    learned, learned_sources, split_sources = learned_contexts(manifest, folds, queries, chunks)
    metrics_path = RANKAWARE / 'rankaware_metrics.json'
    metrics = load_json(metrics_path)
    if metrics['question_ids'] != pooled:
        raise ValueError('Archived learned rankings and reported question IDs differ')

    full_facts = {qid: gold_facts(queries[qid]) for qid in pooled}
    normalized = {qid: [_norm(fact) for fact in facts] for qid, facts in full_facts.items()}
    if any(not facts or not all(facts) for facts in normalized.values()):
        raise ValueError('Every reader question must have nonempty labeled gold facts')
    chunk_texts = [_norm(chunk['text']) for chunk in chunks]
    needles = {fact for facts in normalized.values() for fact in facts}
    first = gold_chunk_index(needles, chunk_texts)
    contexts, missing = {}, {}
    for qid in pooled:
        this_gold = make_gold_context(normalized[qid], first, bge[qid], chunk_texts)
        unavailable = [index for index, fact in enumerate(normalized[qid]) if fact not in first]
        if unavailable:
            missing[qid] = unavailable
        contexts[qid] = {'no_context': [], 'bge': bge[qid][:10], 'rules': learned['rules'][qid],
                         'final': learned['final'][qid], 'gold': this_gold}
        if not unavailable and not all(any(fact in chunk_texts[cid] for cid in this_gold[:6]) for fact in normalized[qid]):
            raise ValueError(f'Gold K=6 prefix does not contain every representable fact for qid {qid}')

    coverage = {name: cohort_coverage(ids, contexts, normalized, chunk_texts)
                for name, ids in [('pooled', pooled), ('fixed_test', fixed)]}
    verify_full_metrics(coverage, metrics)
    sample = sample_stratified(fixed, queries, fold_by_id, SAMPLE_SIZE, SEED)
    coverage['sample'] = cohort_coverage(sample['qids'], contexts, normalized, chunk_texts)
    gold_audit = {'unique_missing_facts': len(needles - first.keys()), 'missing_fact_indices_by_qid': missing,
                  'cohorts': {name: {'n': len(ids), 'facts': sum(len(normalized[qid]) for qid in ids),
                                     'missing_facts': sum(len(missing.get(qid, ())) for qid in ids),
                                     'questions_with_missing_facts': sum(qid in missing for qid in ids)}
                              for name, ids in [('pooled', pooled), ('fixed_test', fixed), ('sample', sample['qids'])]}}
    rows = [{'qid': qid, 'query': queries[qid]['query'], 'answer': queries[qid]['answer'],
             'question_type': queries[qid]['question_type'], 'fold': fold_by_id[qid],
             'gold_facts': full_facts[qid], 'contexts': contexts[qid]} for qid in sample['qids']]
    used = sorted({cid for row in rows for ids in row['contexts'].values() for cid in ids})
    reader_chunks = {str(cid): {key: chunks[cid][key] for key in CHUNK_FIELDS} for cid in used}
    inputs = {'rows': rows, 'chunks': reader_chunks, 'coverage': coverage, 'gold_audit': gold_audit,
              'provenance': {'folds': provenance(FOLDS), 'queries': provenance(QUERIES_JSON),
                             'chunks': provenance(CHUNKS_JSONL), 'bge_rankings': provenance(BGE),
                             'bge_export': provenance(BGE_EXPORT), 'rankaware_metrics': provenance(metrics_path),
                             'bge_reference': 'Unmasked FP32 exact cosine dense ranking without article cap',
                             'learned_rankings': learned_sources, 'final_splitter_files': split_sources,
                             'metadata_fields': ['source', 'title', 'published_at']}}
    return sample, inputs


def main():
    sample, inputs = build_contexts()
    save_once(OUT / 'sample_ids.json', sample)
    save_once(OUT / 'contexts.json', inputs)
    print(f"Verified 2,251 pooled and 1,574 fixed-test contexts; froze {sample['n']} reader questions", flush=True)


if __name__ == '__main__':
    main()
