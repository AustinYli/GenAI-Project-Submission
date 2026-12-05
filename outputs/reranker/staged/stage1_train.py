"""Train one fold-local LoRA cross-encoder with strict pairwise ranking groups."""

import argparse
from collections import defaultdict
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from common.data import load_chunks
from common.rerank import CrossEncoderReranker
from hybrid_claims.llm_generate import write_json
from hybrid_claims.reranker_step1 import MODEL, REVISION, MAX_LENGTH


STAGED = Path(__file__).resolve().parent
FOLDS = ROOT / 'outputs' / 'split_training' / 'cv' / 'folds.json'
SNAPSHOT = ROOT / 'cache' / 'hf' / 'hub' / 'models--BAAI--bge-reranker-large' / 'snapshots' / REVISION
BETAS = {'dpo_01': 0.1, 'dpo_10': 1.0, 'bt': None}
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGETS = r'roberta\.encoder\.layer\.\d+\.(?:attention\.self\.(?:query|key|value)|attention\.output\.dense|intermediate\.dense|output\.dense)'
LR = 1e-4
GROUP_BATCH = 32
EPOCHS = 2
WARMUP = 0.05
SEED = 13


def dpo_loss(scores, references, beta):
    adjusted = scores.float() - references.detach().float()
    return -F.logsigmoid(beta * (adjusted[..., :1] - adjusted[..., 1:])).mean()


def bt_loss(scores):
    scores = scores.float()
    return -F.logsigmoid(scores[..., :1] - scores[..., 1:]).mean()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_groups(fold, chunks):
    fold_bytes = FOLDS.read_bytes()
    partitions = json.loads(fold_bytes)['folds'][fold]
    train, heldout, test = (set(partitions[name]) for name in ('train', 'heldout', 'test'))
    if train & heldout or train & test or heldout & test:
        raise ValueError('The frozen fold partitions overlap')
    groups_bytes = (STAGED / fold / 'groups.json').read_bytes()
    groups = json.loads(groups_bytes)['groups']
    if not groups:
        raise ValueError(f'{fold} has no training groups')
    training_qids = set()
    for group in groups:
        qid, query = group['qid'], group['query']
        ids = [group['positive'], *group['negatives']]
        references = group['references']
        if type(qid) is not int or qid not in train:
            raise ValueError(f'Training group contains an out-of-pool qid {qid}')
        if (not isinstance(query, str) or not query.strip() or len(ids) != 5 or ids[0] in ids[1:]
                or any(type(cid) is not int or not 0 <= cid < len(chunks) for cid in ids)
                or len(references) != 5 or not all(math.isfinite(value) for value in references)):
            raise ValueError(f'Malformed preference group for qid {qid}')
        training_qids.add(qid)
    return groups, {'folds_sha256': sha256(fold_bytes).hexdigest(),
                    'groups_sha256': sha256(groups_bytes).hexdigest(), 'training_qids': sorted(training_qids)}


def load_base(device='cuda'):
    if not (SNAPSHOT / 'model.safetensors').is_file():
        raise FileNotFoundError(f'Missing pinned checkpoint {SNAPSHOT}')
    return CrossEncoderReranker(str(SNAPSHOT), device=device, fp16=True, max_length=MAX_LENGTH)


def attach_lora(base):
    from peft import LoraConfig, TaskType, get_peft_model

    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=TARGETS, modules_to_save=['classifier'], bias='none',
    ))
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    return model


def load_adapter(checkpoint, device='cuda'):
    """Load a fresh pinned FP16 base and adapter with the original classifier retained."""
    from peft import PeftModel

    reranker = load_base(device)
    model = PeftModel.from_pretrained(reranker.model, str(checkpoint), is_trainable=False,
                                      autocast_adapter_dtype=False)
    return model.to(device=device, dtype=torch.float16).eval(), reranker.tokenizer


def pack_pairs(groups):
    """Share a list query's score for a chunk among all pairs in the microbatch."""
    positions = {}
    flat_indices = []
    for group in groups:
        for cid in (group['positive'], *group['negatives']):
            key = group['query'], cid
            flat_indices.append(positions.setdefault(key, len(positions)))
    return list(positions), flat_indices


def backward_groups(model, tokenizer, chunks, batch, microbatch, beta, dtype, scaler, optimizer):
    while True:
        optimizer.zero_grad(set_to_none=True)
        weighted_losses = []
        try:
            for start in range(0, len(batch), microbatch):
                groups = batch[start:start + microbatch]
                pairs, positions = pack_pairs(groups)
                pairs = [(query, chunks[cid]['text']) for query, cid in pairs]
                tokens = tokenizer(pairs, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors='pt')
                tokens = tokens.to('cuda')
                with torch.autocast('cuda', dtype=dtype):
                    logits = model(**tokens, return_dict=True).logits.view(-1)
                    scores = logits[torch.tensor(positions, dtype=torch.long, device='cuda')].reshape(-1, 5)
                if beta is None:
                    loss = bt_loss(scores)
                else:
                    refs = torch.tensor([group['references'] for group in groups], dtype=torch.float32, device='cuda')
                    loss = dpo_loss(scores, refs, beta)
                weighted = loss * (len(groups) / len(batch))
                scaler.scale(weighted).backward()
                weighted_losses.append(weighted.detach())
        except torch.cuda.OutOfMemoryError:
            if microbatch == 1:
                raise
        else:
            return torch.stack(weighted_losses).sum().item(), microbatch
        optimizer.zero_grad(set_to_none=True)
        tokens = logits = scores = loss = weighted = None
        weighted_losses.clear()
        gc.collect()
        torch.cuda.empty_cache()
        microbatch = max(1, microbatch // 2)
        print(f'Retrying the accumulation group with microbatch {microbatch} after a CUDA memory error.', flush=True)


def record_epoch(directory, model, optimizer, scheduler, scaler, record):
    checkpoint = directory / f"epoch_{record['epoch']}"
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    pending = Path(tempfile.mkdtemp(prefix=f'{checkpoint.name}_pending_', dir=directory))
    model.save_pretrained(pending, safe_serialization=True)
    torch.save({'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state()}, pending / 'resume.pt')
    write_json(pending / 'checkpoint.json', record)
    pending.rename(checkpoint)


def resume_epoch(directory, model, optimizer, scheduler, scaler, record):
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

    checkpoint = directory / f"epoch_{record['epoch']}"
    set_peft_model_state_dict(model, load_peft_weights(str(checkpoint), device='cpu'))
    state = torch.load(checkpoint / 'resume.pt', map_location='cpu', weights_only=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state(state['cuda_rng'])


def train(groups, chunks, directory, design, records):
    from transformers import get_linear_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError('Stage 1 training requires CUDA')
    variant = design['variant']
    dtype = {'fp16': torch.float16, 'bf16': torch.bfloat16}[design['dtype']]
    torch.manual_seed(SEED)
    reranker = load_base()
    model = attach_lora(reranker.model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    batches_per_epoch = math.ceil(len(groups) / GROUP_BATCH)
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(batches_per_epoch * EPOCHS * WARMUP),
                                                batches_per_epoch * EPOCHS)
    scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
    by_list = defaultdict(list)
    keys = []
    list_lengths = {}
    for index, group in enumerate(groups):
        key = group['qid'], group['list_index'], group['query']
        keys.append(key)
        by_list[key].append(index)
        longest = len(group['query']) + max(len(chunks[cid]['text'])
                    for cid in (group['positive'], *group['negatives']))
        list_lengths[key] = max(list_lengths.get(key, 0), longest)
    microbatch = design['initial_microbatch']
    if records:
        resume_epoch(directory, model, optimizer, scheduler, scaler, records[-1])
        microbatch = records[-1]['final_microbatch']
    for epoch in range(len(records) + 1, EPOCHS + 1):
        lists = list(by_list)
        random.Random(SEED + epoch - 1).shuffle(lists)
        order = [index for key in lists for index in by_list[key]]
        seen = skipped = 0
        sum_loss = 0.0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for start in range(0, len(order), GROUP_BATCH):
            indices = sorted(order[start:start + GROUP_BATCH], key=lambda index: list_lengths[keys[index]])
            batch = [groups[index] for index in indices]
            loss, microbatch = backward_groups(model, reranker.tokenizer, chunks, batch, microbatch,
                                                BETAS[variant], dtype, scaler, optimizer)
            if not math.isfinite(loss):
                raise ValueError(f'Non-finite training loss in epoch {epoch}')
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            else:
                skipped += 1
            seen += len(batch)
            sum_loss += loss * len(batch)
            if epoch == 1 and start == 0 and microbatch == design['initial_microbatch']:
                # Use available memory to combine more score requests in the next microbatch.
                if microbatch < 16 and torch.cuda.max_memory_reserved() < 5 * (1024**3):
                    microbatch = min(16, microbatch * 2)
                    print(f'Using {microbatch} groups per microbatch after the first memory check.', flush=True)
            if torch.cuda.memory_reserved() > 7 * (1024**3):
                torch.cuda.empty_cache()
            if start % (GROUP_BATCH * 20) == 0 or seen == len(order):
                print(f"{design['fold']} {variant} epoch {epoch} {seen:,}/{len(order):,} groups, "
                      f'loss {sum_loss / seen:.5f}, {seen / (time.perf_counter() - started):.1f} groups/s', flush=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        record = {'epoch': epoch, 'path': f'epoch_{epoch}', 'groups': seen, 'seconds': seconds,
                  'gpu_hours': seconds / 3600, 'mean_loss': sum_loss / seen, 'skipped_optimizer_steps': skipped,
                  'optimizer_steps': batches_per_epoch - skipped, 'final_microbatch': microbatch,
                  'trainable_parameters': sum(param.numel() for param in trainable),
                  'peak_reserved_gib': torch.cuda.max_memory_reserved() / 1024**3}
        record_epoch(directory, model, optimizer, scheduler, scaler, record)
        records.append(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=('fold_1', 'fold_2'), required=True)
    parser.add_argument('--variant', choices=BETAS, required=True)
    parser.add_argument('--microbatch', type=int, default=8)
    parser.add_argument('--dtype', choices=('fp16', 'bf16'), default='fp16')
    args = parser.parse_args()
    if not 1 <= args.microbatch <= GROUP_BATCH:
        parser.error(f'--microbatch must be from 1 through {GROUP_BATCH}')
    chunks = load_chunks()
    groups, checks = load_groups(args.fold, chunks)
    directory = STAGED / args.fold / args.variant
    directory.mkdir(parents=True, exist_ok=True)
    design = {**checks, 'fold': args.fold, 'variant': args.variant, 'beta': BETAS[args.variant],
              'model': MODEL, 'revision': REVISION, 'max_length': MAX_LENGTH, 'reference_dtype': 'fp16',
              'dtype': args.dtype, 'lr': LR, 'warmup': WARMUP, 'epochs': EPOCHS, 'effective_batch': GROUP_BATCH,
              'initial_microbatch': args.microbatch, 'seed': SEED, 'groups': len(groups), 'gradient_checkpointing': True,
              'padding_order': 'Sort by approximate length within each shuffled accumulation batch',
              'r': LORA_R, 'lora_alpha': LORA_ALPHA, 'lora_dropout': LORA_DROPOUT, 'classifier_trainable': True}
    design_file, trial_file = directory / 'design.json', directory / 'trial.json'
    execution_file = directory / 'execution.json'
    execution = {'shuffle': 'Seeded list shuffle, groups stay adjacent within a list',
                 'shared_forward': 'One score per distinct query and chunk in each microbatch',
                 'effective_group_batch': GROUP_BATCH}
    if execution_file.exists():
        if read_json(execution_file) != execution:
            raise ValueError(f'Execution policy differs at {execution_file}')
    else:
        write_json(execution_file, execution)
    if design_file.is_file():
        if read_json(design_file) != design:
            raise ValueError(f'Training inputs differ from the frozen design at {design_file}')
    else:
        write_json(design_file, design)
    records = []
    for epoch in range(1, EPOCHS + 1):
        checkpoint = directory / f'epoch_{epoch}'
        if checkpoint.exists():
            if len(records) != epoch - 1 or not all((checkpoint / name).is_file() for name in (
                'checkpoint.json', 'resume.pt', 'adapter_model.safetensors', 'adapter_config.json',
            )):
                raise ValueError(f'Incomplete epoch sequence at {checkpoint}')
            record = read_json(checkpoint / 'checkpoint.json')
            if record['epoch'] != epoch or record['groups'] != len(groups):
                raise ValueError(f'Checkpoint metadata differs from the frozen design at {checkpoint}')
            records.append(record)
    if trial_file.is_file():
        summary = read_json(trial_file)
        if len(records) != EPOCHS or summary['checkpoints'] != records:
            raise ValueError(f'Trial metadata differs from the epoch checkpoints at {trial_file}')
        return
    if len(records) < EPOCHS:
        train(groups, chunks, directory, design, records)
    seconds = sum(record['seconds'] for record in records)
    write_json(trial_file, {**design, 'seconds': seconds, 'gpu_hours': seconds / 3600,
                            'checkpoints': records, 'complete': True})


if __name__ == '__main__':
    main()
