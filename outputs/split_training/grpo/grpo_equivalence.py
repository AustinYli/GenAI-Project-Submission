"""Compare shared prefix KV and prompt gradients with the plain Qwen paths."""

import argparse
from copy import deepcopy
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
import random
import sys
from time import perf_counter

import torch
from transformers import DynamicCache


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
CV = OUT.parent / 'cv'
sys.path.insert(0, str(ROOT))

from common.data import load_json, load_queries
from hybrid_claims.llm_generate import DESIGN, write_json
from hybrid_claims.split_training_dpo import MODELS, verified_cv_fold
from hybrid_claims.split_training_generation import demo_messages, user_turn


SEED = DESIGN['seed']
MAX_NEW_TOKENS = DESIGN['decomp']['max_new_tokens']
GREEDY_QUESTIONS = 30
GRADIENT_GROUPS = 5
DRAWS = 8
LOGP_TOLERANCE = 1e-3
GRADIENT_TOLERANCE = 0.01


def few_shot_prefix_length(tokenizer):
    transcript = tokenizer.apply_chat_template(demo_messages(), tokenize=False, add_generation_prompt=False)
    return len(tokenizer(transcript, add_special_tokens=False)['input_ids'])


def prefix_inputs(input_ids, attention_mask, prefix_length=None):
    """Put masked padding after the reusable prefix while keeping token positions and total width."""
    if input_ids.ndim != 2 or input_ids.shape != attention_mask.shape or not input_ids.shape[0]:
        raise ValueError('The prefix cache requires a nonempty 2D batch with a matching mask')
    mask = attention_mask.bool()
    width = input_ids.size(1)
    positions = torch.arange(width, device=input_ids.device).unsqueeze(0)
    lengths = mask.sum(dim=1)
    starts = (width - lengths).unsqueeze(1)
    if not torch.equal(mask, positions >= starts):
        raise ValueError('The prefix cache expects left-padded prompts')
    maximum = int(lengths.min().item()) - 1
    if maximum < 1:
        raise ValueError('A prompt has no cacheable prefix and suffix')
    if prefix_length is None:
        beginning = input_ids.gather(1, starts + positions[:, :maximum])
        shared = torch.all(beginning == beginning[:1], dim=0)
        differing = (~shared).nonzero()
        prefix_length = int(differing[0, 0].item()) if differing.numel() else maximum
    if not 1 <= prefix_length <= maximum:
        raise ValueError('The cached prefix must leave at least one active token in every prompt')
    prefix = input_ids.gather(1, starts + positions[:, :prefix_length])
    if not torch.equal(prefix, prefix[:1].expand_as(prefix)):
        raise ValueError('Tokenized few-shot demonstrations are not an identical prefix of every input')
    sources = torch.where(positions < prefix_length, starts + positions,
                          torch.where(positions < prefix_length + starts, positions - prefix_length, positions))
    return prefix[:1], input_ids.gather(1, sources), attention_mask.gather(1, sources)


@torch.no_grad()
def generate_with_shared_prefix(model, input_ids, attention_mask, *, generation_config, prefix_length=None, **kwargs):
    """Generate from the current policy with a fresh cache and restore the original padded input IDs."""
    if (model.training or (kwargs.get('num_beams', generation_config.num_beams) or 1) != 1
            or kwargs.get('use_cache', generation_config.use_cache) is False
            or kwargs.get('cache_implementation', generation_config.cache_implementation) not in (None, 'dynamic')
            or any(key in kwargs for key in ('past_key_values', 'position_ids', 'inputs_embeds'))):
        raise ValueError('The shared prefix supports eval-mode generation with one beam and a dynamic cache')
    prefix, packed, mask = prefix_inputs(input_ids, attention_mask, prefix_length)
    prefix_mask = torch.ones_like(prefix)
    cached = model(input_ids=prefix, attention_mask=prefix_mask, use_cache=True, logits_to_keep=1).past_key_values
    if not isinstance(cached, DynamicCache) or cached.get_seq_length() != prefix.size(1):
        raise ValueError('The policy could not produce the expected DynamicCache prefix')
    n = kwargs.get('num_return_sequences', generation_config.num_return_sequences) or 1
    cached.batch_repeat_interleave(input_ids.size(0) * n)
    result = model.generate(input_ids=packed, attention_mask=mask, generation_config=generation_config,
                            past_key_values=cached, **kwargs)
    sequences = result if isinstance(result, torch.Tensor) else result.sequences
    sequences[:, :input_ids.size(1)] = input_ids.repeat_interleave(n, dim=0)
    return result


def token_logp(logits, target):
    scores = logits.float()
    return scores.gather(-1, target.unsqueeze(-1)).squeeze(-1) - scores.logsumexp(dim=-1)


def full_logp(model, prompt, completion):
    inputs = torch.cat((prompt, completion), dim=1)
    logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
    return token_logp(logits[:, prompt.size(1) - 1:-1], completion)


class UnsupportedSharedPrompt(RuntimeError):
    pass


def shared_prompt(model, prompt):
    prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    cache = prefill.past_key_values
    if not isinstance(cache, DynamicCache) or cache.get_seq_length() != prompt.size(1):
        raise UnsupportedSharedPrompt('Gradient checkpointing leaves the Qwen prompt KV cache empty in training mode')
    if model.training and not any(keys is not None and keys.requires_grad for keys, _, _ in cache):
        raise UnsupportedSharedPrompt('The prompt cache is detached from the trainable model')
    return prefill.logits, cache


def shared_logp(model, first_logits, prefix_cache, completion):
    if completion.size(1) == 1:
        return token_logp(first_logits, completion)
    # A new cache object may append the suffix without changing the saved prefix tensors or detaching their graph.
    cache = DynamicCache(prefix_cache, config=model.config)
    tail = model(input_ids=completion[:, :-1], past_key_values=cache, use_cache=True,
                 logits_to_keep=completion.size(1) - 1).logits
    return token_logp(torch.cat((first_logits, tail), dim=1), completion)


def gradient_rows(model):
    return {name: parameter.grad.detach().float().cpu() if parameter.grad is not None else None
            for name, parameter in model.named_parameters() if parameter.requires_grad}


def relative_gradient_norm(left, right):
    if left.keys() != right.keys() or not left:
        raise ValueError('Gradient records must cover the same trainable parameters')
    squared, reference = 0.0, 0.0
    for name in left:
        baseline, trial = left[name], right[name]
        if baseline is not None:
            reference += baseline.square().sum(dtype=torch.float64).item()
        if trial is None:
            if baseline is not None:
                squared += baseline.square().sum(dtype=torch.float64).item()
        else:
            delta = trial if baseline is None else trial - baseline
            squared += delta.square().sum(dtype=torch.float64).item()
    if reference == 0:
        if squared != 0:
            return None
        raise ValueError('The gradient comparison yielded no nonzero reference gradient')
    return (squared / reference) ** 0.5


def group_forward(model, prompt, completions, *, shared):
    model.zero_grad(set_to_none=True)
    if shared:
        with torch.autocast(device_type=prompt.device.type, dtype=torch.bfloat16, enabled=prompt.is_cuda):
            first, cache = shared_prompt(model, prompt)
    values = []
    for index, completion in enumerate(completions):
        with torch.autocast(device_type=prompt.device.type, dtype=torch.bfloat16, enabled=prompt.is_cuda):
            logp = shared_logp(model, first, cache, completion) if shared else full_logp(model, prompt, completion)
        # Fixed nonzero cotangents compare the log-probability gradients directly, without selecting by archive rewards.
        weight = (index - (len(completions) - 1) / 2) / (len(completions) * MAX_NEW_TOKENS)
        (weight * logp.sum()).backward(retain_graph=shared and index + 1 < len(completions))
        values.append(logp.detach().cpu())
    gradients = gradient_rows(model)
    model.zero_grad(set_to_none=True)
    return values, gradients


def gradient_errors(plain, shared):
    plain_logp, plain_grad = plain
    shared_logp_values, shared_grad = shared
    max_logp_error = max((reference - trial).abs().max().item()
                         for reference, trial in zip(plain_logp, shared_logp_values, strict=True))
    relative = relative_gradient_norm(plain_grad, shared_grad)
    return {'max_logp_abs_error': max_logp_error, 'relative_lora_gradient_error': relative,
            'numeric_pass': max_logp_error <= LOGP_TOLERANCE and relative is not None and relative <= GRADIENT_TOLERANCE}


def prompt_texts(tokenizer, queries, qids):
    history = demo_messages()
    return [tokenizer.apply_chat_template([*history, user_turn(queries[qid]['query'])], tokenize=False,
                                          add_generation_prompt=True) for qid in qids]


def greedy_config(model, tokenizer):
    config = deepcopy(model.generation_config)
    config.max_new_tokens = MAX_NEW_TOKENS
    config.do_sample = False
    config.num_return_sequences = 1
    config.temperature = config.top_p = config.top_k = None
    config.repetition_penalty = 1.0
    config.pad_token_id = tokenizer.pad_token_id
    config.use_cache = True
    config.cache_implementation = None
    return config


def verify_prefix(model, tokenizer, queries, qids, batch_size):
    model.eval()
    prompts = prompt_texts(tokenizer, queries, qids)
    config = greedy_config(model, tokenizer)
    prefix_length = few_shot_prefix_length(tokenizer)
    differences, same_token_rows, batches = [], 0, 0
    seconds = {'plain': 0.0, 'cached': 0.0}
    device = next(model.parameters()).device
    for start in range(0, len(qids), batch_size):
        inputs = tokenizer(prompts[start:start + batch_size], add_special_tokens=False,
                           padding=True, return_tensors='pt').to(device)
        width = inputs.input_ids.size(1)
        with torch.no_grad():
            started = perf_counter()
            baseline = model.generate(**inputs, generation_config=config)[:, width:].cpu()
            seconds['plain'] += perf_counter() - started
            try:
                started = perf_counter()
                trial = generate_with_shared_prefix(model, inputs.input_ids, inputs.attention_mask,
                                                    generation_config=config, prefix_length=prefix_length)[:, width:].cpu()
            except (ValueError, RuntimeError) as error:
                return {'passed': False, 'qids': qids, 'questions_compared': start, 'prefix_tokens': prefix_length,
                        'batch_size': batch_size, 'seconds': seconds, 'reason': f'{type(error).__name__}: {error}'}
            seconds['cached'] += perf_counter() - started
        plain_text = tokenizer.batch_decode(baseline, skip_special_tokens=True)
        shared_text = tokenizer.batch_decode(trial, skip_special_tokens=True)
        ids = qids[start:start + batch_size]
        for qid, a, b, at, bt in zip(ids, plain_text, shared_text, baseline, trial, strict=True):
            if a != b:
                differences.append({'qid': qid, 'plain': a, 'cached': b})
            same_token_rows += int(torch.equal(at, bt))
        batches += 1
        print(f'Prefix check {min(start + batch_size, len(qids))}/{len(qids)} questions', flush=True)
    return {'passed': not differences, 'qids': qids, 'questions_compared': len(qids), 'prefix_tokens': prefix_length,
            'batch_size': batch_size, 'batches': batches, 'identical_token_rows': same_token_rows,
            'differences': differences, 'seconds': seconds,
            'reason': 'Identical decoded greedy splits' if not differences else 'Greedy splits changed'}


def verify_gradients(model, tokenizer, queries, qids):
    path = CV / 'fold_1' / '3b_few' / 'samples8.json'
    archive = load_json(path)
    saved = archive['settings']
    if (saved['model'] != '3b' or saved['prompt'] != 'few' or saved['examples'] != demo_messages()
            or saved['base_precision'] != 'nf4' or saved['n'] != DRAWS or saved['adapter'] is not None):
        raise ValueError('Archived completions do not match the frozen few-shot NF4 sampler')
    with path.open('rb') as stream:
        archive_sha = file_digest(stream, 'sha256').hexdigest()
    model.train()
    device = next(model.parameters()).device
    prompts = [tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids.to(device)
               for text in prompt_texts(tokenizer, queries, qids)]
    checkpointing_error = None
    try:
        shared_prompt(model, prompts[0])
    except UnsupportedSharedPrompt as error:
        checkpointing_error = str(error)
    if checkpointing_error:
        model.gradient_checkpointing_disable()
    groups = []
    diagnostic_error = None
    for qid, prompt in zip(qids, prompts, strict=True):
        texts = archive['rows'][str(qid)]['texts']
        if len(texts) != DRAWS:
            raise ValueError(f'Archived question {qid} does not have {DRAWS} completions')
        ids = tokenizer(texts, add_special_tokens=False)['input_ids']
        completions = [torch.tensor([item[:MAX_NEW_TOKENS] if len(item) >= MAX_NEW_TOKENS
                                     else [*item, tokenizer.eos_token_id]], dtype=torch.long, device=device) for item in ids]
        try:
            torch.manual_seed(SEED + qid)
            plain = group_forward(model, prompt, completions, shared=False)
            torch.manual_seed(SEED + qid)
            shared = group_forward(model, prompt, completions, shared=True)
            errors = gradient_errors(plain, shared)
        except (torch.OutOfMemoryError, UnsupportedSharedPrompt) as error:
            diagnostic_error = f'{type(error).__name__}: {error}'
            model.zero_grad(set_to_none=True)
            break
        groups.append({'qid': qid, 'completion_tokens': [item.size(1) for item in completions], **errors})
        del plain, shared
        print(f'Gradient check {len(groups)}/{len(qids)} groups. {errors}', flush=True)
    if checkpointing_error:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    passed = not checkpointing_error and len(groups) == len(qids) and all(row['numeric_pass'] for row in groups)
    return {'passed': passed, 'qids': qids, 'archive_sha256': archive_sha, 'groups': groups,
            'logp_tolerance': LOGP_TOLERANCE, 'relative_lora_gradient_tolerance': GRADIENT_TOLERANCE,
            'checkpointed_candidate_error': checkpointing_error, 'diagnostic_error': diagnostic_error,
            'numeric_diagnostic_gradient_checkpointing': not bool(checkpointing_error),
            'dropout': 0.05, 'completion_source': 'Archived text retokenized, with EOS appended below the token cap',
            'reason': ('Shared prompt matched the plain path' if passed else checkpointing_error
                       or diagnostic_error or 'Log-probability or LoRA gradient tolerance was exceeded')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('check', choices=('prefix', 'gradient'))
    parser.add_argument('--batch-size', type=int, default=4, help='Question batch size for the greedy prefix check')
    parser.add_argument('--diagnostic', action='store_true', help='Save a separate diagnostic without replacing the gate')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.check == 'prefix' and args.batch_size < 2):
        parser.error('The prefix comparison requires at least two questions per batch')
    suffix = '_diagnostic' if args.diagnostic else ''
    output = OUT / f'{args.check}_equivalence{suffix}.json'
    if output.exists():
        raise FileExistsError(f'Reuse the saved GRPO {args.check} check at {output}')
    queries = load_queries()
    fold = verified_cv_fold(load_json(CV / 'folds.json'), 'fold_1', queries)
    count = GREEDY_QUESTIONS if args.check == 'prefix' else GRADIENT_GROUPS
    qids = random.Random(SEED).sample(sorted(fold['train']), count)
    if args.check == 'prefix':
        qids.sort(key=lambda qid: (len(queries[qid]['query']), qid))
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    from grpo_train import Policy

    policy = Policy(queries, qids, prefix=False)
    model, tokenizer = policy.model, policy.tokenizer
    if args.check == 'prefix':
        result = verify_prefix(model, tokenizer, queries, qids, args.batch_size)
    else:
        result = verify_gradients(model, tokenizer, queries, qids)
    result.update(model=MODELS['3b'][0], revision=MODELS['3b'][1], precision='nf4', fold='fold_1', seed=SEED,
                  peak_reserved_gib=torch.cuda.max_memory_reserved() / (1024 ** 3),
                  gpu_job_wall_seconds=perf_counter() - started,
                  versions={item: version(item) for item in ('torch', 'transformers', 'peft', 'bitsandbytes')})
    write_json(output, result)
    print(f'{args.check}: {"PASS" if result["passed"] else "FAIL"}. {result["reason"]}', flush=True)


if __name__ == '__main__':
    main()
