"""Write the Step 2 gate after auditing all four trained splitter arms."""

from pathlib import Path

from train_rankaware import (
    CV, FOLDS, LEARNING_RATES, OUT, digest, load_queries, preference_rows, read_json,
    save_result, test_splits, training_design, training_records, verified_cv_fold,
)
from stage1_select import save_markdown_once


def assemble():
    manifest_path = CV / 'folds.json'
    manifest, queries = read_json(manifest_path), load_queries()
    pair_summary = read_json(OUT / 'pair_build.json')
    pair_arms = {(arm['fold'], arm['prompt']): arm for arm in pair_summary['arms']}
    if len(pair_arms) != 4 or pair_summary['design']['folds_sha256'] != digest(manifest_path):
        raise ValueError('Unexpected Step 1 inputs for Step 2')
    arms = []
    for name in FOLDS:
        fold = verified_cv_fold(manifest, name, queries)
        for prompt in ('zero', 'few'):
            arm = OUT / name / f'3b_{prompt}'
            pairs_path = arm / 'pairs.json'
            rows, qids = preference_rows(read_json(pairs_path), fold, prompt, queries)
            if digest(pairs_path) != pair_arms[name, prompt]['pairs_sha256']:
                raise ValueError(f'Training pair digest differs from Step 1 for {name}/{prompt}')
            design = training_design(name, prompt, digest(pairs_path), digest(manifest_path), qids)
            test_splits(arm, design, fold, queries)
            selection_path, test_path = arm / 'selection.json', arm / 'test_provenance.json'
            selection, test = read_json(selection_path), read_json(test_path)
            training = []
            for lr in LEARNING_RATES:
                trial, _, training_hash = training_records(arm, design, lr)
                row = read_json(trial / 'training.json')
                training.append({**row, 'path': trial.relative_to(OUT).as_posix(), 'sha256': training_hash})
            arms.append({'fold': name, 'prompt': prompt, 'precision': design['precision'], 'pairs': len(rows),
                         'n_heldout': len(fold['heldout']), 'n_test': len(fold['test']), 'selection': selection,
                         'selection_sha256': digest(selection_path), 'test': test,
                         'test_provenance_sha256': digest(test_path), 'training': training,
                         'path': arm.relative_to(OUT).as_posix()})
    gpu_seconds = sum(sum(costs(arm)) for arm in arms)
    return {'schema': 1, 'folds_sha256': digest(manifest_path), 'pair_build_sha256': digest(OUT / 'pair_build.json'),
            'arms': arms, 'gpu_seconds': gpu_seconds}


def costs(arm):
    tried = arm['selection']['trials']
    return (sum(row['gpu_job_wall_seconds'] for row in arm['training']),
            sum(row['generation_job_wall_seconds'] for row in tried),
            sum(row['candidate_gpu_seconds'] for row in tried),
            sum(row['runtime']['gpu_job_wall_seconds'] for row in tried),
            arm['test']['generation_batch_seconds'])


def render(data):
    lines = ['# Step 2 held-out splitter checkpoint selection', '',
             'Qwen2.5-3B-Instruct used BF16 for zero-shot and 4-bit NF4 with BF16 compute for few-shot. '
             'Each arm trained LoRA adapters at both learning rates for three epochs. The trainer used '
             'rank 16, alpha 32, dropout 0.05, all linear layers, beta 0.1, and an effective batch of eight. '
             'Epoch checkpoints retain optimizer and RNG state for resumption.', '',
             'Every checkpoint generated greedy splits for its own held-out questions. Matched BGE hybrid '
             'lists, per-list reranker C, article cap two, and exact-K top-up were used for scoring. The '
             'reranker was that fold’s previously selected Stage 1 DPO adapter. Selection maximized held-out '
             'complete@10, with ties resolved by earlier epoch and then smaller learning rate.', '',
             'The audit verified each train pair, each held-out generation and score file, and hashes for '
             'all selected adapters. Each fold’s outer-test IDs were absent from its training and selection '
             'inputs. All checkpoint choices were saved before generating any test splits, and each test '
             'question received one greedy completion from its own fold’s selected splitter.', '',
             '| Fold | Prompt | Precision | Pairs | Held-out | Test | Selected LR | Epoch | Held-out complete@10 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for arm in data['arms']:
        winner = arm['selection']['selected']
        path = Path(winner['path']).relative_to(OUT).as_posix()
        lines.append(f"| {arm['fold']} | {arm['prompt']} | {arm['precision']} | {arm['pairs']:,} | "
                     f"{arm['n_heldout']:,} | {arm['n_test']:,} | {winner['lr']:g} | "
                     f"[{winner['epoch']}]({path}) | {winner['complete@10']:.2%} |")
    lines.extend(['', '## Every tried checkpoint', '',
                  '| Fold | Prompt | LR | Epoch | Held-out complete@10 | Selected |',
                  '|---|---|---:|---:|---:|---|'])
    for arm in data['arms']:
        for trial in arm['selection']['trials']:
            selected = 'Yes' if trial == arm['selection']['selected'] else '—'
            lines.append(f"| {arm['fold']} | {arm['prompt']} | {trial['lr']:g} | {trial['epoch']} | "
                         f"{trial['complete@10']:.2%} | {selected} |")
    lines.extend(['', '## Recorded GPU work', '',
                  '| Fold | Prompt | Training (s) | Held-out generation (s) | BGE operations (s) | '
                  'New held-out reranking (s) | Test generation (s) | Total (h) | Peak train VRAM (GiB) |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for arm in data['arms']:
        gpu = costs(arm)
        formatted = ' | '.join(f'{value:.1f}' for value in gpu)
        peak = max(row['peak_vram_gib'] for row in arm['training'])
        lines.append(f"| {arm['fold']} | {arm['prompt']} | {formatted} | {sum(gpu) / 3600:.3f} | {peak:.2f} |")
    lines.extend(['', f"Recorded Step 2 GPU work totaled **{data['gpu_seconds'] / 3600:.3f} hours**. "
                  'Training and held-out reranking use GPU-job wall times. BGE timings cover GPU-backed '
                  'embedding and dense-index calls. Test generation sums timed generation batches.', '',
                  'In the first launch, the second learning rate in the same Python process slowed to '
                  'around 160 seconds per optimization step. It was stopped after eight steps, about 22 '
                  'minutes of additional work outside the recorded total. The runner restarted that rate '
                  'in a fresh process and retained the completed first-rate checkpoints. '
                  '[Initial training log](run_20261124_071620.log)', '',
                  'The first fold 2 few-shot attempt also slowed sharply near the GPU memory limit. '
                  'The log reached ten optimizer steps and about 30 minutes of additional work. '
                  'The rerun cleared the CUDA allocator cache more often and used the same precision, '
                  'batch, and optimizer settings. [Fold 2 training log](run_20261124_075546.log)', '',
                  'Fold 1 few-shot test generation stalled with 240 saved splits. The run resumed from '
                  'that cache and capped subsequent few-shot generation batches at eight. The trained '
                  'adapter, prompt and greedy decoder settings were identical across the two attempts. '
                  'The stalled batch added about 27 minutes of wall time outside the timed generation batches. '
                  '[Initial test-generation log](run_20261124_113355.log)', '',
                  '[Audit and timing summary](step2_summary.json)', ''])
    for arm in data['arms']:
        path = arm['path']
        lines.append(f"- {arm['fold']} {arm['prompt']} [Checkpoint selection]({path}/selection.json) · "
                     f"[Test provenance]({path}/test_provenance.json)")
    return '\n'.join([*lines, ''])


if __name__ == '__main__':
    summary = assemble()
    save_result(OUT / 'step2_summary.json', summary)
    save_markdown_once(OUT / 'STEP2_TRAINING.md', render(summary))
    print(f'Wrote {OUT / "STEP2_TRAINING.md"}', flush=True)
