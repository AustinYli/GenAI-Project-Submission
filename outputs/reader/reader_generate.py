"""Run the frozen Qwen reader with a smoke gate and resumable prompt-keyed caches."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import gc
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from packaging.version import Version


OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
MODEL = 'Qwen/Qwen3-8B'
REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
SNAPSHOT = OUT / 'hf' / 'hub' / 'models--Qwen--Qwen3-8B' / 'snapshots' / REVISION
ROWS = ('no_context', 'bge', 'rules', 'final', 'gold')
PASSES = [(row, 10) for row in ROWS] + [(row, 6) for row in ROWS[1:]]
MAX_INPUT = 4096
APPROVED_MAX_INPUT = 4116
INPUT_LIMIT_OVERRIDE = 'input_limit_override.json'
MAX_NEW = 48
FLUSH = 50
SMOKE_SIZE = 20
SMOKE_FORMAT_MINIMUM = 0.95
BATCH_SIZES = (4, 2, 1)
MEMORY_FRACTION = 0.92
SMOKE_RECHECK = 'smoke_recheck.json'
SMOKE_RECHECK_REPORT = 'SMOKE_RECHECK.md'
SYSTEM_CONTEXT = 'You answer questions about news articles using only the numbered passages.'
SYSTEM_NONE = 'You answer questions about news articles.'
ANSWER_FORMAT = 'Answer: <Yes or No for a yes/no question; otherwise the shortest name or phrase>'


@dataclass(frozen=True)
class Job:
    qid: int
    prompt_sha256: str
    tokens: list[int]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def publish_text(path, value):
    if path.exists():
        if path.read_text(encoding='utf-8') != value:
            raise ValueError(f'Existing artifact differs at {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(value, encoding='utf-8', newline='\n')
    pending.rename(path)


def publish_json(path, value):
    publish_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def key(row, k):
    return f'{row}_K{k}'


def messages(question, passages):
    query_line = f'Question: {question}'
    if not passages:
        content = f'{query_line}\n\nReply in exactly one line:\n{ANSWER_FORMAT}'
        system = SYSTEM_NONE
    else:
        rendered = [f"[{i}] Source: {chunk['source']} | Title: {chunk['title']} | "
                    f"Published: {chunk['published_at']}\n{chunk['text']}"
                    for i, chunk in enumerate(passages, 1)]
        content = ('Passages:\n' + '\n'.join(rendered) + f'\n{query_line}\n\nReply in exactly two lines:\n'
                   + ANSWER_FORMAT + '\nCitations: <the numbers of every passage you used, for example [1][4]>')
        system = SYSTEM_CONTEXT
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]


def verify_model_files(snapshot):
    index_path = snapshot / 'model.safetensors.index.json'
    names = set(read_json(index_path)['weight_map'].values())
    if len(names) != 5 or any(Path(name).name != name or (snapshot / name).stat().st_size < 1024**2
                              for name in names):
        raise ValueError('The pinned Qwen3-8B snapshot is incomplete')
    return {'snapshot': snapshot.relative_to(OUT).as_posix(), 'weight_index_sha256': digest(index_path),
            'weight_shards': {name: (snapshot / name).stat().st_size for name in sorted(names)},
            'tokenizer_sha256': digest(snapshot / 'tokenizer.json'),
            'tokenizer_config_sha256': digest(snapshot / 'tokenizer_config.json')}


def run_design(context_path, sample_path):
    versions = {name: version(name) for name in ('transformers', 'bitsandbytes', 'torch', 'accelerate',
                                                 'huggingface-hub')}
    if Version(versions['transformers']) < Version('4.51'):
        raise RuntimeError('Qwen3 requires transformers 4.51 or later in the project environment')
    return {'model': MODEL, 'revision': REVISION, 'versions': versions, **verify_model_files(SNAPSHOT),
            'contexts_sha256': digest(context_path), 'sample_ids_sha256': digest(sample_path),
            'settings': {'quantization': '4-bit NF4, double quantization, BF16 compute',
                         'max_input_tokens': MAX_INPUT, 'max_new_tokens': MAX_NEW, 'enable_thinking': False,
                         'do_sample': False, 'padding_side': 'left', 'batch_sizes': list(BATCH_SIZES),
                         'cuda_allocator_fraction': MEMORY_FRACTION, 'attention': 'sdpa',
                         'flush_every': FLUSH, 'chunk_text': 'original indexed excerpt, including its wrapper',
                         'passage_metadata': ['source', 'title', 'published_at']}}


def sample_rows():
    document = read_json(OUT / 'contexts.json')
    sample = read_json(OUT / 'sample_ids.json')['qids']
    index = {row['qid']: row for row in document['rows']}
    if len(sample) != 600 or len(set(sample)) != 600 or set(sample) != index.keys() or len(document['rows']) != 600:
        raise ValueError('The context and sample artifacts must cover the same 600 distinct questions')
    return [index[qid] for qid in sample], document['chunks']


def build_jobs(tokenizer, rows, chunks, row_name, k):
    prompts = []
    for row in rows:
        ids = row['contexts'][row_name][:k]
        expected = 0 if row_name == 'no_context' else k
        if len(ids) != expected or len(ids) != len(set(ids)):
            raise ValueError(f'Invalid reader context for {row_name} K={k}, question {row["qid"]}')
        prompt = tokenizer.apply_chat_template(messages(row['query'], [chunks[str(cid)] for cid in ids]),
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts.append(prompt)
    tokens = tokenizer(prompts, add_special_tokens=False, padding=False, truncation=False)['input_ids']
    return [Job(row['qid'], sha256(prompt.encode('utf-8')).hexdigest(), sequence)
            for row, prompt, sequence in zip(rows, prompts, tokens, strict=True)]


def input_stats(jobs, limit=MAX_INPUT):
    counts = sorted(len(job.tokens) for job in jobs)
    return {'min': counts[0], 'median': median(counts), 'mean': sum(counts) / len(counts),
            'p95': counts[math.ceil(0.95 * len(counts)) - 1], 'max': counts[-1],
            'over_limit_qids': [job.qid for job in jobs if len(job.tokens) > limit]}


def print_input_stats(name, stats, limit=MAX_INPUT):
    print(f'{name} input tokens min={stats["min"]}, median={stats["median"]:.0f}, '
          f'mean={stats["mean"]:.1f}, p95={stats["p95"]}, max={stats["max"]}, '
          f'over {limit}={len(stats["over_limit_qids"])}', flush=True)


def contained_record(file, expected, *, append_newline=False, allow_think=False):
    if not file.is_file():
        return {}
    data = file.read_bytes()
    rows = {}
    offset = 0
    for line in data.splitlines(keepends=True):
        try:
            record = json.loads(line)
        except (UnicodeError, json.JSONDecodeError):
            if offset + len(line) != len(data) or line.endswith(b'\n'):
                raise
            # Preserve the interrupted write separately before restoring the JSONL boundary.
            fragment = file.with_name(f'{file.name}.interrupted_{sha256(line).hexdigest()[:12]}')
            if not fragment.exists():
                fragment.write_bytes(line)
            with file.open('r+b') as handle:
                handle.truncate(offset)
                os.fsync(handle.fileno())
            break
        qid = record['qid']
        job = expected.get(qid)
        if (qid in rows or job is None or record['prompt_sha256'] != job.prompt_sha256
                or record['input_tokens'] != len(job.tokens) or not isinstance(record['output'], str)
                or record['finish_reason'] not in ('eos', 'length') or (record['think'] and not allow_think)
                or type(record['reused']) is not bool or not 0 < record['generated_tokens'] <= MAX_NEW
                or not math.isfinite(record['seconds']) or record['seconds'] < 0):
            raise ValueError(f'Unexpected or stale cache record for question {qid} in {file.name}')
        rows[qid] = record
        offset += len(line)
    else:
        if data and not data.endswith(b'\n') and append_newline:
            with file.open('ab') as handle:
                handle.write(b'\n')
                handle.flush()
                os.fsync(handle.fileno())
    return rows


def cached_source(bank, record):
    signature = record['prompt_sha256']
    existing = bank.get(signature)
    if existing is not None:
        fields = ('output', 'raw_tokens_text', 'input_tokens', 'generated_tokens', 'finish_reason', 'think', 'seconds')
        if any(existing[field] != record[field] for field in fields):
            raise ValueError(f'Conflicting outputs for the same prompt {signature}')
    else:
        bank[signature] = record


class Journal:
    def __init__(self, path):
        self.path = path
        self.pending = []

    def append(self, row):
        self.pending.append(row)
        if len(self.pending) >= FLUSH:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        encoded = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                          for row in self.pending).encode('utf-8')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('ab') as file:
            file.write(encoded)
            file.flush()
            os.fsync(file.fileno())
        self.pending.clear()


class FrozenReader:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.model = None
        self.batch_index = 0
        self.max_input = MAX_INPUT
        self.load_seconds = 0.0
        self.peak_reserved_mib = 0

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('This NF4 reader requires a CUDA GPU with BF16 support')
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(str(SNAPSHOT), local_files_only=True,
            quantization_config=config, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
        self.config = deepcopy(self.model.generation_config)
        self.config.do_sample = False
        self.config.max_new_tokens = MAX_NEW
        self.config.temperature = self.config.top_p = self.config.top_k = self.config.min_p = None
        self.config.pad_token_id = self.tokenizer.pad_token_id
        eos = self.config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        if not self.eos or not self.model.is_loaded_in_4bit:
            raise ValueError('The model failed to load with the expected 4-bit configuration and EOS tokens')
        torch.cuda.synchronize()
        self.load_seconds = perf_counter() - start
        torch.cuda.empty_cache()
        print(f'Loaded {MODEL} {REVISION} in {self.load_seconds:.1f} seconds', flush=True)

    def generate_batch(self, jobs):
        import torch

        began = perf_counter()
        inputs = self.tokenizer.pad({'input_ids': [job.tokens for job in jobs],
                                     'attention_mask': [[1] * len(job.tokens) for job in jobs]},
                                    padding=True, return_tensors='pt')
        if inputs['attention_mask'].sum(dim=1).tolist() != [len(job.tokens) for job in jobs]:
            raise ValueError('Batch padding changed prompt length')
        width = inputs['input_ids'].shape[1]
        if width > self.max_input:
            raise ValueError('Padded input exceeds the frozen token budget')
        inputs = inputs.to('cuda')
        with torch.inference_mode():
            result = self.model.generate(**inputs, generation_config=self.config)[:, width:].cpu().tolist()
        elapsed = (perf_counter() - began) / len(jobs)
        self.peak_reserved_mib = max(self.peak_reserved_mib, torch.cuda.max_memory_reserved() // (1024**2))
        records = []
        for job, generated in zip(jobs, result, strict=True):
            stop = next((i for i, tok in enumerate(generated) if tok in self.eos), None)
            continuation = generated if stop is None else generated[:stop]
            literal = self.tokenizer.decode(continuation, skip_special_tokens=False,
                                            clean_up_tokenization_spaces=False)
            output = self.tokenizer.decode(continuation, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)
            records.append({'qid': job.qid, 'prompt_sha256': job.prompt_sha256, 'output': output,
                            'input_tokens': len(job.tokens), 'generated_tokens': len(generated) if stop is None else stop + 1,
                            'seconds': elapsed, 'reused': False, 'finish_reason': 'length' if stop is None else 'eos',
                            'think': '<think>' in literal.casefold(), 'raw_tokens_text': literal})
        del inputs
        if torch.cuda.memory_reserved() > 6.7 * 1024**3:
            torch.cuda.empty_cache()
        return records

    def next_batch(self, pending, position):
        import torch

        if self.model is None:
            self.load()
        while True:
            batch = pending[position:position + BATCH_SIZES[self.batch_index]]
            try:
                return self.generate_batch(batch)
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1 or self.batch_index + 1 == len(BATCH_SIZES):
                    raise
            self.batch_index += 1
            gc.collect()
            torch.cuda.empty_cache()
            print(f'CUDA OOM. Reducing batch size to {BATCH_SIZES[self.batch_index]}', flush=True)


def run_pass(reader, row, k, jobs, bank, *, allow_think=False):
    name = key(row, k)
    path = OUT / 'generations' / f'{name}.jsonl'
    starts = perf_counter()
    wanted = {job.qid: job for job in jobs}
    # The smoke and full run share a single cache. Only the full pass reads beyond the smoke IDs.
    records = contained_record(path, wanted, append_newline=True, allow_think=allow_think)
    for record in records.values():
        cached_source(bank, record)
    journal = Journal(path)
    pending = {}
    try:
        for job in jobs:
            if job.qid in records:
                continue
            source = bank.get(job.prompt_sha256)
            if source is not None:
                record = {**source, 'qid': job.qid, 'reused': True}
                records[job.qid] = record
                journal.append(record)
            else:
                pending.setdefault(job.prompt_sha256, []).append(job)
        actions = sorted((group[0] for group in pending.values()), key=lambda job: (len(job.tokens), job.qid))
        position = 0
        last = len(records)
        while position < len(actions):
            block = reader.next_batch(actions, position)
            for generated in block:
                if not allow_think and generated['think']:
                    raise ValueError(f'{name} generated a thinking tag for question {generated["qid"]}')
                cached_source(bank, generated)
                for i, job in enumerate(pending[generated['prompt_sha256']]):
                    record = {**generated, 'qid': job.qid, 'reused': bool(i)}
                    records[job.qid] = record
                    journal.append(record)
            position += len(block)
            if len(records) - last >= FLUSH or position == len(actions):
                print(f'{name}: {len(records)}/{len(jobs)} records, {position}/{len(actions)} new prompts', flush=True)
                last = len(records)
    finally:
        journal.flush()
    if set(records) != set(wanted):
        raise ValueError(f'Missing generation records for {name}')
    reused = sum(record['reused'] for record in records.values())
    return records, {'row': row, 'k': k, 'rows': len(records), 'reused': reused, 'new': len(records) - reused,
                     'wall_seconds': perf_counter() - starts,
                     'gpu_seconds': sum(record['seconds'] for record in records.values() if not record['reused'])}


def smoke(reader, rows, chunks, design):
    from reader_scoring import parse_response

    output = OUT / 'smoke.json'
    if output.is_file():
        saved = read_json(output)
        if saved['design'] != design or saved['qids'] != [row['qid'] for row in rows[:SMOKE_SIZE]]:
            raise ValueError('Existing smoke artifacts do not match the experiment inputs')
        return saved
    subset = rows[:SMOKE_SIZE]
    bank = {}
    summaries = {}
    for row in ROWS:
        name = key(row, 10)
        jobs = build_jobs(reader.tokenizer, subset, chunks, row, 10)
        stats = input_stats(jobs)
        print_input_stats(name, stats)
        if stats['over_limit_qids']:
            summaries[row] = {'passed': False, 'input_tokens': stats, 'raw_examples': [], 'count': 0,
                              'error': f'Input exceeds {MAX_INPUT} tokens. No input was truncated.'}
            continue
        records, timing = run_pass(reader, row, 10, jobs, bank, allow_think=True)
        parsed = [parse_response(records[job.qid]['output'], 0 if row == 'no_context' else 10) for job in jobs]
        compliant = sum(item['format_compliant'] for item in parsed)
        thinks = [qid for qid, record in records.items() if record['think']]
        capped = [qid for qid, record in records.items() if record['finish_reason'] == 'length']
        passed = compliant / SMOKE_SIZE >= SMOKE_FORMAT_MINIMUM and not thinks and not capped
        examples = [records[job.qid] for job in jobs[:5]]
        print(f'{name}: {compliant}/{SMOKE_SIZE} correct format, {len(thinks)} thinking tags, '
              f'{len(capped)} outputs reached the generation limit', flush=True)
        for example in examples:
            print(f'QID {example["qid"]}\n{example["raw_tokens_text"]}\n', flush=True)
        summaries[row] = {'passed': passed, 'input_tokens': stats, 'raw_examples': examples, 'count': SMOKE_SIZE,
                          'format_compliant': compliant, 'format_rate': compliant / SMOKE_SIZE,
                          'thinking_qids': thinks, 'length_capped_qids': capped, 'timing': timing}
    report = {'design': design, 'qids': [row['qid'] for row in subset], 'rows': summaries,
              'passed': all(summary['passed'] for summary in summaries.values()),
              'model_load_seconds': reader.load_seconds, 'peak_reserved_mib': reader.peak_reserved_mib}
    publish_json(output, report)
    render_smoke(report)
    return report


def render_smoke(report):
    lines = ['# Frozen reader smoke test', '', f"Gate **{'PASS' if report['passed'] else 'FAIL'}**", '',
             f"Model `{MODEL}` at `{REVISION}`. Each row uses the first {SMOKE_SIZE} sampled questions at K=10. "
             'The gate requires at least 95% format compliance per row, zero thinking tags, and zero '
             'input or output truncations.', '',
             '| Row | Format | Thinking tags | Length-capped outputs | Input tokens min / median / mean / p95 / max | Gate |',
             '|---|---:|---:|---:|---|---|']
    for row, saved in report['rows'].items():
        stats = saved['input_tokens']
        tokens = f"{stats['min']} / {stats['median']:.0f} / {stats['mean']:.1f} / {stats['p95']} / {stats['max']}"
        format_rate = f"{saved['format_compliant']}/{saved['count']}" if saved['count'] else '—'
        lines.append(f"| {row} | {format_rate} | {len(saved.get('thinking_qids', []))} | "
                     f"{len(saved.get('length_capped_qids', []))} | {tokens} | {'Pass' if saved['passed'] else 'Fail'} |")
    for row, saved in report['rows'].items():
        lines.extend(['', f'## {row}', ''])
        if 'error' in saved:
            lines.extend([saved['error'], f"Questions over the input budget {saved['input_tokens']['over_limit_qids']}"])
        if saved.get('thinking_qids') or saved.get('length_capped_qids'):
            lines.append(f"Thinking tags {saved.get('thinking_qids', [])} and length caps {saved.get('length_capped_qids', [])}.")
        for example in saved['raw_examples']:
            lines.extend([f"Question {example['qid']}", '', '```text', example['raw_tokens_text'], '```', ''])
    lines.extend(['', '[Sampled IDs](sample_ids.json) · [Contexts](contexts.json) · [Smoke checks](smoke.json)', ''])
    publish_text(OUT / 'SMOKE_REPORT.md', '\n'.join(lines))


def recheck_smoke(tokenizer, rows, chunks, design, *, print_examples=False):
    from reader_scoring import NO_CONTEXT_MAX_WORDS, parse_response

    original_path = OUT / 'smoke.json'
    original = read_json(original_path)
    sample = [row['qid'] for row in rows[:SMOKE_SIZE]]
    if (original['design'] != design or original['qids'] != sample
            or set(original['rows']) != set(ROWS) or not (OUT / 'SMOKE_REPORT.md').is_file()):
        raise ValueError('Original smoke artifacts do not match the frozen experiment')
    jobs = build_jobs(tokenizer, rows, chunks, 'no_context', 10)
    path = OUT / 'generations' / 'no_context_K10.jsonl'
    records = contained_record(path, {job.qid: job for job in jobs}, allow_think=True)
    previous = original['rows']['no_context']
    if previous['count'] != SMOKE_SIZE or not set(sample) <= records.keys():
        raise ValueError('Missing original no-context smoke records')
    if (previous['input_tokens'] != input_stats(jobs[:SMOKE_SIZE])
            or previous['raw_examples'] != [records[qid] for qid in sample[:5]]
            or set(previous['thinking_qids']) != {qid for qid in sample if records[qid]['think']}
            or set(previous['length_capped_qids']) != {qid for qid in sample if records[qid]['finish_reason'] == 'length'}):
        raise ValueError('Cached no-context smoke records differ from the archived checks')
    parsed = {qid: parse_response(records[qid]['output'], 0) for qid in sample}
    count = sum(row['format_compliant'] for row in parsed.values())
    rate = count / SMOKE_SIZE
    passed = (rate >= SMOKE_FORMAT_MINIMUM and not previous['thinking_qids'] and not previous['length_capped_qids']
              and not previous['input_tokens']['over_limit_qids'])
    updated = {**original['rows'], 'no_context': {**previous, 'format_compliant': count,
                                                 'format_rate': rate, 'passed': passed}}
    examples = [{'qid': qid, 'answer': parsed[qid]['answer'], 'format_compliant': parsed[qid]['format_compliant']}
                for qid in sample[:5]]
    policy = {'no_context': 'first nonempty line, optional Answer: label', 'max_words': NO_CONTEXT_MAX_WORDS,
              'minimum_format_rate': SMOKE_FORMAT_MINIMUM}
    result = {**original, 'rows': updated, 'passed': all(row['passed'] for row in updated.values()),
              'policy': policy, 'original_smoke_sha256': digest(original_path), 'parsed_examples': examples}
    publish_json(OUT / SMOKE_RECHECK, result)
    lines = ['# No-context smoke recheck', '', f"Gate **{'PASS' if result['passed'] else 'FAIL'}**", '',
             f'The same 20 cached no-context outputs scored **{count}/20 ({rate:.0%})** under the revised rule. '
             f'The first non-empty line supplies a short answer of at most {NO_CONTEXT_MAX_WORDS} words with '
             'an optional `Answer:` label. The 95% gate applies to every row. The original safety and format '
             'checks carry forward for the four retrieval rows.', '', '| Question ID | Parsed answer | Format compliant |',
             '|---:|---|---|']
    for row in examples:
        answer = row['answer'].replace('|', '\\|')
        lines.append(f"| {row['qid']} | {answer} | {'Yes' if row['format_compliant'] else 'No'} |")
    lines.extend(['', f'[Original smoke report](SMOKE_REPORT.md) · [Recheck data]({SMOKE_RECHECK})', ''])
    publish_text(OUT / SMOKE_RECHECK_REPORT, '\n'.join(lines))
    if print_examples:
        print(f'no_context_K10 recheck: {count}/{SMOKE_SIZE} compliant, from cached outputs', flush=True)
        for row in examples:
            print(f"QID {row['qid']} parsed answer {row['answer']!r}, compliant={row['format_compliant']}", flush=True)
    return result


def verify_input_limit(tokenizer, rows, chunks, limit):
    path = OUT / INPUT_LIMIT_OVERRIDE
    if limit == MAX_INPUT:
        if path.exists():
            raise ValueError('Resume this run with its saved revised input cap')
        return None
    if limit != APPROVED_MAX_INPUT:
        raise ValueError('The approved revised input cap is 4,116 tokens')
    exceptions = []
    for row, k in PASSES:
        for job in build_jobs(tokenizer, rows, chunks, row, k):
            size = len(job.tokens)
            if size > limit:
                raise ValueError(f'{key(row, k)} question {job.qid} exceeds the approved input cap at {size} tokens')
            if size > MAX_INPUT:
                exceptions.append({'pass': key(row, k), 'qid': job.qid, 'input_tokens': size})
    publish_json(path, {'original_max_input_tokens': MAX_INPUT, 'effective_max_input_tokens': limit,
                        'reason': 'User approved a higher input cap to preserve the exact prompts without truncation.',
                        'prompts_over_original_cap': exceptions})
    return digest(path)


def full(reader, rows, chunks, design, limit):
    gate = recheck_smoke(reader.tokenizer, rows, chunks, design)
    if not gate['passed']:
        raise ValueError('A passing smoke test with the exact same experiment inputs is required')
    override_sha256 = verify_input_limit(reader.tokenizer, rows, chunks, limit)
    reader.max_input = limit
    bank = {}
    passes = {}
    for row, k in PASSES:
        name = key(row, k)
        jobs = build_jobs(reader.tokenizer, rows, chunks, row, k)
        stats = input_stats(jobs, limit)
        print_input_stats(name, stats, limit)
        if stats['over_limit_qids']:
            raise ValueError(f'{name} would truncate inputs for qids {stats["over_limit_qids"]}')
        timing_path = OUT / 'passes' / f'{name}.json'
        timing = read_json(timing_path) if timing_path.exists() else None
        if timing is not None:
            path = OUT / 'generations' / f'{name}.jsonl'
            records = contained_record(path, {job.qid: job for job in jobs})
            if len(records) != len(jobs) or digest(path) != timing['generation_sha256']:
                raise ValueError(f'Previously completed cache changed for {name}')
            for record in records.values():
                cached_source(bank, record)
        else:
            _, timing = run_pass(reader, row, k, jobs, bank)
            timing.update(phase_input_tokens=stats, generation_sha256=digest(OUT / 'generations' / f'{name}.jsonl'))
            publish_json(timing_path, timing)
        passes[name] = timing
    metadata = OUT / 'run_metadata.json'
    cap = {'effective_max_input_tokens': limit, 'input_limit_override_sha256': override_sha256}
    if metadata.exists():
        previous = read_json(metadata)
        if previous['passes'] != passes or any(previous[field] != value for field, value in {**design, **cap}.items()):
            raise ValueError('Existing run metadata differs from the completed experiment')
    else:
        publish_json(metadata, {**design, **cap, 'smoke': gate, 'passes': passes,
                                'model_load_seconds': gate['model_load_seconds'] + reader.load_seconds,
                                'peak_reserved_mib': max(gate['peak_reserved_mib'], reader.peak_reserved_mib)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('smoke', 'full'))
    parser.add_argument('--max-input-tokens', type=int, choices=(MAX_INPUT, APPROVED_MAX_INPUT))
    args = parser.parse_args()
    if args.phase == 'smoke' and args.max_input_tokens is not None:
        parser.error('--max-input-tokens applies to the full run only')
    design = run_design(OUT / 'contexts.json', OUT / 'sample_ids.json')
    publish_json(OUT / 'design.json', design)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True, padding_side='left')
    rows, chunks = sample_rows()
    reader = FrozenReader(tokenizer)
    if args.phase == 'smoke':
        result = recheck_smoke(tokenizer, rows, chunks, design, print_examples=True)
        if not result['passed']:
            raise SystemExit(3)
    else:
        cap_path = OUT / INPUT_LIMIT_OVERRIDE
        saved_limit = read_json(cap_path)['effective_max_input_tokens'] if cap_path.is_file() else MAX_INPUT
        full(reader, rows, chunks, design, args.max_input_tokens or saved_limit)


if __name__ == '__main__':
    main()
