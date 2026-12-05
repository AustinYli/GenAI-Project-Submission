"""On-policy GRPO with grouped retrieval rewards and fold-local pilot gating."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import gc
from hashlib import file_digest
from importlib.metadata import version
import json
from math import fsum, sqrt
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CV = OUT.parent / 'cv'
STAGED = ROOT / 'outputs' / 'reranker' / 'staged'
sys.path[:0] = [str(ROOT), str(STAGED)]

from common.data import load_queries
from hybrid_claims.split_training_dpo import LORA_SETTINGS, MODELS, build_lora_config, load_base_model, verified_cv_fold
from hybrid_claims.split_training_generation import DESIGN, demo_messages, user_turn
from stage1_select import fingerprint


SEED = 13
COMPLETIONS = 8
GROUPS = 4
MAX_NEW_TOKENS = 128
EPSILON = 0.2
DENOMINATOR = COMPLETIONS * GROUPS * MAX_NEW_TOKENS
RATES = (5e-6, 2e-5)
FOLDS = ('fold_1', 'fold_2')
PILOT_QUESTIONS = 300


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def publish(path, payload):
    if path.is_file():
        if load_json(path) != payload:
            raise ValueError(f'Existing GRPO artifact differs at {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    pending.rename(path)


def advantages(rewards):
    if len(rewards) != COMPLETIONS:
        raise ValueError('Each GRPO reward group must contain eight completions')
    if any(type(reward) is not int or reward < 0 for reward in rewards):
        raise ValueError('Reward must count nonnegative integer gold facts')
    mean = fsum(rewards) / COMPLETIONS
    spread = sqrt(fsum((reward - mean) ** 2 for reward in rewards) / COMPLETIONS)
    return [(reward - mean) / (spread + 1e-6) for reward in rewards]


def token_loss(logps, old_logps, advantage, *, denominator=DENOMINATOR, mask=None):
    import torch

    if logps.shape != old_logps.shape or denominator <= 0:
        raise ValueError('Invalid GRPO token shapes or normalization')
    ratio = torch.exp(logps - old_logps.detach())
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - EPSILON, 1 + EPSILON) * advantage)
    if mask is not None:
        surrogate = surrogate * mask
    return -surrogate.sum() / denominator


class DynamicBatch:
    def __init__(self):
        self.groups = []
        self.dropped = 0

    @property
    def needed(self):
        return GROUPS - len(self.groups)

    def add(self, qid, outputs, rewards):
        if self.needed <= 0 or len(outputs) != COMPLETIONS:
            raise ValueError('Cannot add an incorrectly sized or surplus rollout group')
        values = advantages(rewards)
        if any(values):
            self.groups.append((qid, outputs, values))
        else:
            self.dropped += 1


@dataclass(frozen=True)
class Completion:
    tokens: list[int]
    text: str


def generation_config(model, tokenizer, n):
    config = deepcopy(model.generation_config)
    config.do_sample = n > 1
    config.temperature = 0.8 if n > 1 else None
    config.top_p = 0.95 if n > 1 else None
    config.top_k = 0 if n > 1 else None
    config.num_return_sequences = n
    config.repetition_penalty = 1.0
    config.max_new_tokens = MAX_NEW_TOKENS
    config.pad_token_id = tokenizer.pad_token_id
    config.use_cache = True
    config.cache_implementation = None
    return config


class Policy:
    def __init__(self, queries, qids, *, prefix):
        import torch
        from peft import get_peft_model

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('GRPO requires CUDA NF4 with BF16 compute')
        torch.manual_seed(SEED)
        torch.cuda.set_per_process_memory_fraction(0.92)
        base, self.tokenizer = load_base_model('3b', 'nf4')
        self.tokenizer.padding_side = 'left'
        self.model = get_peft_model(base, build_lora_config())
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.enable_input_require_grads()
        self.parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.device = next(self.model.parameters()).device
        self.prefix = prefix
        if prefix:
            from grpo_equivalence import few_shot_prefix_length

            self.prefix_length = few_shot_prefix_length(self.tokenizer)
        self.cadence = 10
        self.oom_count = 0
        self.sample_size = COMPLETIONS
        self.question_batch = 2
        self.greedy_batch = 16
        self.config = {n: generation_config(self.model, self.tokenizer, n) for n in (1, 2, 4, 8)}
        history = demo_messages()
        formatted = [self.tokenizer.apply_chat_template([*history, user_turn(queries[qid]['query'])],
                                                        tokenize=False, add_generation_prompt=True) for qid in qids]
        tokenized = self.tokenizer(formatted, add_special_tokens=False, truncation=False)['input_ids']
        self.prompts = dict(zip(qids, tokenized, strict=True))

    def memory_retry(self):
        import torch

        self.oom_count += 1
        self.cadence = 1
        gc.collect()
        torch.cuda.empty_cache()

    def _generate(self, qids, n, draws_per_call):
        import torch

        self.model.eval()
        prompts = [self.prompts[qid] for qid in qids]
        batch = self.tokenizer.pad({'input_ids': prompts, 'attention_mask': [[1] * len(p) for p in prompts]},
                                   padding=True, return_tensors='pt').to(self.device)
        width = batch['input_ids'].shape[1]
        draws = [[] for _ in qids]
        with torch.no_grad():
            for offset in range(0, n, draws_per_call):
                count = min(draws_per_call, n - offset)
                config = deepcopy(self.config[count])
                config.do_sample = n > 1
                if n > 1:
                    config.temperature, config.top_p, config.top_k = 0.8, 0.95, 0
                if self.prefix and n > 1:
                    from grpo_equivalence import generate_with_shared_prefix

                    output = generate_with_shared_prefix(self.model, batch['input_ids'], batch['attention_mask'],
                                                         generation_config=config, prefix_length=self.prefix_length)
                else:
                    output = self.model.generate(**batch, generation_config=config)
                stop = config.eos_token_id
                eos = {stop} if isinstance(stop, int) else set(stop)
                tokens = output[:, width:].cpu().tolist()
                for i, sequence in enumerate(tokens):
                    length = next((j + 1 for j, tok in enumerate(sequence) if tok in eos), len(sequence))
                    ids = sequence[:length]
                    if not 0 < len(ids) <= MAX_NEW_TOKENS:
                        raise ValueError('Invalid sampled completion length')
                    draws[i // count].append(Completion(ids, self.tokenizer.decode(ids, skip_special_tokens=True)))
        return draws

    def generate(self, qids, n):
        import torch

        while True:
            limit = self.question_batch if n > 1 else self.greedy_batch
            use = qids[:limit]
            draws = self.sample_size if n > 1 else 1
            rng_cpu, rng_gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
            try:
                return use, self._generate(use, n, draws)
            except torch.cuda.OutOfMemoryError:
                if len(use) == draws == 1:
                    raise
            torch.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state(rng_gpu)
            self.memory_retry()
            if n == 1:
                self.greedy_batch = max(1, len(use) // 2)
            elif len(use) > 1:
                self.question_batch = max(1, len(use) // 2)
            else:
                self.sample_size = draws // 2
            print(f'CUDA OOM during generation, using question batch {self.question_batch}, '
                  f'{self.sample_size} parallel samples, greedy batch {self.greedy_batch}', flush=True)

    def completion_logps(self, qid, completion):
        import torch

        prompt = self.prompts[qid]
        ids = torch.tensor([prompt + completion.tokens], device=self.device, dtype=torch.long)
        result = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        logits = result.logits[:, len(prompt) - 1:-1].float()
        targets = ids[:, len(prompt):]
        return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(dim=-1)

    def _backward(self, batch, optimizer):
        import torch

        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = []
        for qid, outputs, weights in batch.groups:
            for completion, weight in zip(outputs, weights, strict=True):
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    logps = self.completion_logps(qid, completion)
                    # The only update uses the rollout policy itself as the detached denominator.
                    loss = token_loss(logps, logps.detach(), weight)
                loss.backward()
                totals.append(loss.detach())
        loss_value = float(torch.stack(totals).sum().item())
        if not torch.isfinite(torch.stack(totals)).all():
            raise ValueError('Non-finite GRPO loss')
        return loss_value

    def update(self, batch, optimizer, step):
        import torch

        if batch.needed:
            raise ValueError('GRPO requires four varied groups per optimizer step')
        rng_cpu, rng_gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        try:
            loss = self._backward(batch, optimizer)
        except torch.cuda.OutOfMemoryError:
            loss = None
        if loss is None:
            optimizer.zero_grad(set_to_none=True)
            torch.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state(rng_gpu)
            self.memory_retry()
            loss = self._backward(batch, optimizer)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % self.cadence == 0:
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return loss


def summarize_items(items):
    groups = len(items)
    scores = [score for group in items for score in group['scores']]
    lengths = [length for group in items for length in group['lengths']]
    return {'groups': groups, 'samples': len(scores),
            'drop_rate': sum(item['dropped'] for item in items) / max(groups, 1),
            'reward': fsum(score['reward'] for score in scores) / max(len(scores), 1),
            'invalid_rate': sum(score['invalid'] for score in scores) / max(len(scores), 1),
            'mean_subquestions': fsum(len(score['subquestions']) for score in scores) / max(len(scores), 1),
            'mean_completion_tokens': fsum(lengths) / max(len(lengths), 1)}


def score_with_memory_retry(policy, score, qids, outputs):
    import torch

    try:
        return score(qids, outputs)
    except torch.cuda.OutOfMemoryError:
        pass
    policy.memory_retry()
    return score(qids, outputs)


def run_epoch(policy, retrieval, optimizer, pool, epoch, steps_completed, *, trial=None):
    from grpo_progress import SNAPSHOT_INTERVAL, load_progress, save_progress

    order = list(pool)
    random.Random(SEED + epoch - 1).shuffle(order)
    began_epoch = perf_counter()
    position = 0
    step = steps_completed
    epoch_rows, curve = [], []
    elapsed_before_resume = 0.0
    progress = load_progress(trial, epoch, order, steps_completed, policy, optimizer,
                             restore=load_epoch) if trial is not None else None
    if progress is not None:
        position, step, epoch_rows, curve = progress.position, progress.step, progress.rows, progress.curve
        elapsed_before_resume = progress.elapsed_seconds
        print(f'Resumed {trial.name} epoch {epoch} at {position}/{len(order)} questions and step {step}', flush=True)
    last_save = position
    while position < len(order):
        batch = DynamicBatch()
        rows = []
        timings = dict(generation_seconds=0.0, reward_seconds=0.0, update_seconds=0.0)
        while batch.needed and position < len(order):
            began = perf_counter()
            qids, outputs = policy.generate(order[position:position + batch.needed], COMPLETIONS)
            timings['generation_seconds'] += perf_counter() - began
            position += len(qids)
            began = perf_counter()
            raw = [[completion.text for completion in group] for group in outputs]
            scores = score_with_memory_retry(policy, retrieval.score_gold_count, qids, raw)
            timings['reward_seconds'] += perf_counter() - began
            for qid, completions, reward_rows in zip(qids, outputs, scores, strict=True):
                before = batch.dropped
                batch.add(qid, completions, [row['reward'] for row in reward_rows])
                rows.append({'qid': qid, 'dropped': batch.dropped > before, 'scores': reward_rows,
                             'lengths': [len(completion.tokens) for completion in completions],
                             'outputs': [completion.text for completion in completions]})
        valid_step = batch.needed == 0
        loss = None
        if valid_step:
            step += 1
            began = perf_counter()
            loss = policy.update(batch, optimizer, step)
            timings['update_seconds'] = perf_counter() - began
        stats = {**summarize_items(rows), **timings, 'epoch': epoch, 'step': step if valid_step else None,
                 'loss': loss, 'discarded_varied_groups': len(batch.groups) if not valid_step else 0,
                 'sampled_qids': [row['qid'] for row in rows]}
        curve.append(stats)
        epoch_rows.extend(rows)
        if trial is not None and valid_step and position < len(order) and position - last_save >= SNAPSHOT_INTERVAL:
            elapsed = elapsed_before_resume + perf_counter() - began_epoch
            save_progress(trial, epoch, order, steps_completed, position, step, epoch_rows, curve, elapsed, policy,
                          optimizer)
            last_save = position
        print(f"Epoch {epoch}, {position}/{len(order)} questions, "
              f"step {step if valid_step else 'tail'}, reward {stats['reward']:.3f}, "
              f"drop {stats['drop_rate']:.1%}, invalid {stats['invalid_rate']:.1%}, "
              f"generate {timings['generation_seconds']:.1f}s, reward {timings['reward_seconds']:.2f}s, "
              f"update {timings['update_seconds']:.1f}s", flush=True)
    if sorted(row['qid'] for row in epoch_rows) != sorted(pool):
        raise ValueError('Epoch did not sample the full permitted pool exactly once')
    return epoch_rows, curve, step


def greedy_reward(policy, reward, qids):
    ordered = sorted(qids, key=lambda qid: (len(policy.prompts[qid]), qid))
    position = 0
    records = []
    generation_seconds = reward_seconds = 0.0
    while position < len(ordered):
        began = perf_counter()
        batch, output = policy.generate(ordered[position:], 1)
        elapsed = perf_counter() - began
        generation_seconds += elapsed
        position += len(batch)
        began = perf_counter()
        raw = [group[0].text for group in output]
        rows = score_with_memory_retry(policy, reward.score_greedy, batch, raw)
        reward_seconds += perf_counter() - began
        records.extend({**row, 'raw': text} for row, text in zip(rows, raw, strict=True))
    if sorted(row['qid'] for row in records) != sorted(qids):
        raise ValueError('Greedy reward evaluation changed held-out question IDs')
    return {'reward': fsum(row['reward'] for row in records) / len(records),
            'invalid_rate': sum(row['invalid'] for row in records) / len(records),
            'question_count': len(records), 'seconds': generation_seconds + reward_seconds,
            'generation_seconds': generation_seconds, 'reward_seconds': reward_seconds, 'rows': records}


def training_design(fold, lr, pool, epochs, speedups):
    return {'fold': fold, 'lr': lr, 'train_qids': pool, 'epochs': epochs, 'seed': SEED,
            'folds_sha256': digest(CV / 'folds.json'), 'base': list(MODELS['3b']), 'precision': 'nf4',
            'prompt': DESIGN['decomp']['prompt'], 'examples': demo_messages(), 'lora': LORA_SETTINGS,
            'groups_per_step': GROUPS, 'completions_per_group': COMPLETIONS, 'max_new_tokens': MAX_NEW_TOKENS,
            'temperature': 0.8, 'top_p': 0.95, 'advantage_std': 'population', 'epsilon': EPSILON, 'beta': 0,
            'token_denominator': DENOMINATOR, 'optimizer': 'AdamW, constant learning rate, weight decay zero',
            'versions': {pkg: version(pkg) for pkg in ('transformers', 'torch', 'bitsandbytes', 'peft')},
            'speedups': speedups}


def save_epoch(trial, epoch, policy, optimizer, stats, rollouts, curve):
    import torch

    path = trial / f'epoch_{epoch}'
    if path.exists():
        raise FileExistsError(path)
    pending = Path(tempfile.mkdtemp(prefix=f'epoch_{epoch}_pending_', dir=trial))
    policy.model.save_pretrained(pending, safe_serialization=True)
    torch.save({'optimizer': optimizer.state_dict(), 'rng_cpu': torch.get_rng_state(),
                'rng_gpu': torch.cuda.get_rng_state(), 'cadence': policy.cadence, 'oom_count': policy.oom_count,
                'sample_size': policy.sample_size, 'question_batch': policy.question_batch,
                'greedy_batch': policy.greedy_batch}, pending / 'resume.pt')
    publish(pending / 'epoch.json', {**stats, 'epoch': epoch, 'sha256': fingerprint(pending), 'history': curve})
    publish(pending / 'rollouts.json', {'rows': rollouts})
    pending.rename(path)
    return path


def load_epoch(path, policy, optimizer):
    import torch
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    record = load_json(path / 'epoch.json')
    if record['sha256'] != fingerprint(path):
        raise ValueError(f'Checkpoint digest mismatch at {path}')
    set_peft_model_state_dict(policy.model, load_peft_weights(str(path), device='cpu'))
    state = torch.load(path / 'resume.pt', map_location='cpu', weights_only=True)
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng_cpu'])
    torch.cuda.set_rng_state(state['rng_gpu'])
    for name in ('cadence', 'oom_count', 'sample_size', 'question_batch', 'greedy_batch'):
        setattr(policy, name, state[name])


def load_speedups():
    names = ('reward', 'prefix', 'gradient')
    reports = {name: load_json(OUT / f'{name}_equivalence.json') for name in names}
    if not reports['reward']['passed']:
        print('Reward cache equivalence failed. Using the plain per-question scorer.', flush=True)
    return {name: {'passed': bool(reports[name]['passed']), 'used': bool(reports[name]['passed']) and name != 'gradient',
                   'report_sha256': digest(OUT / f'{name}_equivalence.json')} for name in names}


def train(fold, lr, pilot):
    import torch
    from grpo_reward import GRPOReward

    started = perf_counter()
    queries = load_queries()
    splits = verified_cv_fold(load_json(CV / 'folds.json'), fold, queries)
    pool, heldout = splits['train'], splits['heldout']
    if pilot:
        pool = sorted(random.Random(SEED).sample(sorted(pool), PILOT_QUESTIONS))
    elif load_json(OUT / 'pilot.json')['passed'] is not True:
        raise ValueError('A passing pilot is required for full GRPO training')
    epochs = 1 if pilot else 2
    speedups = load_speedups()
    trial = OUT / fold / ('pilot' if pilot else f'lr_{lr:g}')
    design = training_design(fold, lr, pool, epochs, speedups)
    publish(trial / 'design.json', design)
    if (trial / 'trial.json').exists() and (not pilot or (OUT / 'pilot.json').is_file()):
        saved = load_json(trial / 'trial.json')
        if saved['design_sha256'] != digest(trial / 'design.json'):
            raise ValueError('The saved training trial no longer matches its design')
        return
    torch.cuda.reset_peak_memory_stats()
    policy = Policy(queries, pool + heldout, prefix=speedups['prefix']['used'])
    optimizer = torch.optim.AdamW(policy.parameters, lr=lr, weight_decay=0)
    existing = [trial / f'epoch_{epoch}' for epoch in range(1, epochs + 1) if (trial / f'epoch_{epoch}').is_dir()]
    reports = [load_json(path / 'epoch.json') for path in existing]
    if [row['epoch'] for row in reports] != list(range(1, len(reports) + 1)):
        raise ValueError('Only a continuous prefix of epoch checkpoints may be resumed')
    with GRPOReward(splits['train'], heldout, test_qids=splits['test'],
                    optimized=speedups['reward']['used']) as retrieval:
        before = None
        if pilot:
            target = trial / 'heldout_before.json'
            if not target.exists():
                if reports:
                    raise ValueError('A saved pilot requires its untrained held-out results')
                publish(target, greedy_reward(policy, retrieval, heldout))
            before = load_json(target)
            print(f"Untrained held-out reward {before['reward']:.6f}", flush=True)
        if existing:
            load_epoch(existing[-1], policy, optimizer)
        step = reports[-1]['steps_completed'] if reports else 0
        for epoch in range(len(reports) + 1, epochs + 1):
            rollouts, curve, step = run_epoch(policy, retrieval, optimizer, pool, epoch, step, trial=trial)
            stats = {**summarize_items(rollouts), 'steps_completed': step}
            for key in ('generation_seconds', 'reward_seconds', 'update_seconds'):
                stats[key] = fsum(row[key] for row in curve)
            stats['seconds'] = fsum(stats[key] for key in ('generation_seconds', 'reward_seconds', 'update_seconds'))
            save_epoch(trial, epoch, policy, optimizer, stats, rollouts, curve)
            print(f'Saved {trial.name} epoch {epoch}', flush=True)
        if pilot:
            target = trial / 'heldout_after.json'
            if not target.exists():
                publish(target, greedy_reward(policy, retrieval, heldout))
            after = load_json(target)
    reports = [load_json(trial / f'epoch_{epoch}' / 'epoch.json') for epoch in range(1, epochs + 1)]
    checkpoints = [{'epoch': row['epoch'], 'path': (trial / f"epoch_{row['epoch']}").relative_to(OUT).as_posix(),
                    'sha256': row['sha256']} for row in reports]
    summary_path = trial / 'trial.json'
    if summary_path.exists():
        summary = load_json(summary_path)
    else:
        summary = {'fold': fold, 'lr': lr, 'epochs_done': epochs, 'train_qids': pool,
                   'design_sha256': digest(trial / 'design.json'), 'history': reports, 'checkpoints': checkpoints,
                   'gpu_seconds': fsum(row['seconds'] for row in reports), 'wall_seconds': perf_counter() - started,
                   'cache_clear_steps': policy.cadence, 'cuda_ooms': policy.oom_count,
                   'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3}
        publish(summary_path, summary)
    if pilot:
        def brief(record):
            return {key: val for key, val in record.items() if key != 'rows'}

        publish(OUT / 'pilot.json', {'passed': after['reward'] > before['reward'], 'fold': fold, 'pool_qids': pool,
                                    'lr': lr, 'epochs': epochs, 'heldout_before': brief(before),
                                    'heldout_after': brief(after), 'training': summary, 'speedups': speedups})
        print(f"Pilot held-out mean reward {before['reward']:.6f} → {after['reward']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('pilot', 'train'))
    parser.add_argument('--fold', choices=FOLDS)
    parser.add_argument('--lr', type=float, choices=RATES)
    args = parser.parse_args()
    if args.action == 'pilot':
        if args.fold is not None or args.lr is not None:
            parser.error('The pilot has a fixed fold and learning rate')
        train('fold_1', 2e-5, True)
    else:
        if args.fold is None or args.lr is None:
            parser.error('Full training requires --fold and --lr')
        train(args.fold, args.lr, False)


if __name__ == '__main__':
    main()
