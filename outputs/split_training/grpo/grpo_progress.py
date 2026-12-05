"""Save and restore immutable GRPO progress at complete optimizer updates."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import mkdtemp


OUT = Path(__file__).resolve().parent
SNAPSHOT_INTERVAL = 200
ADAPTER_FILES = ('adapter_config.json', 'adapter_model.safetensors')
STATE_FILES = (*ADAPTER_FILES, 'resume.pt', 'epoch.json', 'rollouts.json')
MEMORY_FIELDS = ('cadence', 'oom_count', 'sample_size', 'question_batch', 'greedy_batch')


@dataclass(frozen=True)
class Progress:
    position: int
    step: int
    rows: list
    curve: list
    elapsed_seconds: float


def digest(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def trial_identity(trial, epoch, order, initial_step):
    trial = Path(trial).resolve()
    if not trial.is_relative_to(OUT.resolve()) or trial == OUT.resolve():
        raise ValueError('Progress snapshots must belong to a GRPO trial')
    if type(epoch) is not int or epoch < 1 or type(initial_step) is not int or initial_step < 0:
        raise ValueError('Invalid GRPO progress epoch or initial optimizer step')
    if not order or any(type(qid) is not int for qid in order) or len(set(order)) != len(order):
        raise ValueError('Progress requires the complete deterministic training question order')
    parent = trial / 'progress' / f'epoch_{epoch}'
    if not parent.resolve().is_relative_to(trial):
        raise ValueError('Progress snapshot path must stay within the trial')
    design_path = trial / 'design.json'
    if set(read_json(design_path)['train_qids']) != set(order):
        raise ValueError('Snapshot question order differs from the approved trial pool')
    fingerprint = {'trial': trial.relative_to(OUT.resolve()).as_posix(), 'epoch': epoch,
                   'design_sha256': digest(design_path), 'initial_step': initial_step,
                   'order_sha256': sha256(json.dumps(list(order), separators=(',', ':')).encode()).hexdigest()}
    return parent, fingerprint


def validate_boundary(progress, order, epoch, initial_step):
    position, step, rows, curve = progress.position, progress.step, progress.rows, progress.curve
    prefix = list(order[:position])
    if (type(position) is not int or not 0 < position < len(order) or type(step) is not int or step <= initial_step
            or type(progress.elapsed_seconds) not in (int, float) or not isfinite(progress.elapsed_seconds)
            or progress.elapsed_seconds < 0 or [row['qid'] for row in rows] != prefix
            or [item['step'] for item in curve] != list(range(initial_step + 1, step + 1))):
        raise ValueError('Progress must end at a completed update and contain its full rollout prefix')
    start = 0
    for item in curve:
        qids = item['sampled_qids']
        group = rows[start:start + len(qids)]
        if (item['epoch'] != epoch or item['loss'] is None or item['discarded_varied_groups'] != 0
                or qids != [row['qid'] for row in group] or any(type(row['dropped']) is not bool for row in group)
                or sum(not row['dropped'] for row in group) != 4):
            raise ValueError('Progress can save only complete four-group optimizer updates')
        start += len(qids)
    if start != position:
        raise ValueError('Progress rollout and optimizer-step cursors disagree')


def save_progress(trial, epoch, order, initial_step, position, step, rows, curve, elapsed_seconds, policy, optimizer):
    import torch

    progress = Progress(position, step, rows, curve, elapsed_seconds)
    validate_boundary(progress, order, epoch, initial_step)
    parent, identity = trial_identity(trial, epoch, order, initial_step)
    path = parent / f'step_{step:06d}'
    if path.exists():
        raise FileExistsError(path)
    parent.mkdir(parents=True, exist_ok=True)
    pending = Path(mkdtemp(prefix=f'{path.name}_pending_', dir=parent))
    policy.model.save_pretrained(pending, safe_serialization=True)
    torch.save({'optimizer': optimizer.state_dict(), 'rng_cpu': torch.get_rng_state(),
                'rng_gpu': torch.cuda.get_rng_state(), **{key: getattr(policy, key) for key in MEMORY_FIELDS}},
               pending / 'resume.pt')
    for name in (*ADAPTER_FILES, 'resume.pt'):
        with (pending / name).open('r+b') as handle:
            os.fsync(handle.fileno())
    write_json(pending / 'epoch.json', {'epoch': epoch, 'steps_completed': step, 'history': curve,
                                       'sha256': {name: digest(pending / name) for name in ADAPTER_FILES}})
    write_json(pending / 'rollouts.json', {'rows': rows})
    write_json(pending / 'snapshot.json', {**identity, 'position': position, 'step': step,
                                          'elapsed_seconds': elapsed_seconds,
                                          'file_sha256': {name: digest(pending / name) for name in STATE_FILES}})
    pending.rename(path)
    return path


def load_progress(trial, epoch, order, initial_step, policy, optimizer, *, restore):
    parent, identity = trial_identity(trial, epoch, order, initial_step)
    committed = [(int(match[1]), path) for path in parent.glob('step_*')
                 if (match := re.fullmatch(r'step_(\d{6,})', path.name)) and path.is_dir()]
    if not committed:
        return None
    expected_step, path = max(committed)
    if not path.resolve().is_relative_to(parent.resolve()):
        raise ValueError(f'Progress checkpoint moved outside its trial at {path}')
    snapshot = read_json(path / 'snapshot.json')
    if (any(snapshot[key] != value for key, value in identity.items()) or snapshot['step'] != expected_step
            or snapshot['file_sha256'] != {name: digest(path / name) for name in STATE_FILES}):
        raise ValueError(f'Progress snapshot identity or fingerprint differs at {path}')
    record = read_json(path / 'epoch.json')
    if record['epoch'] != epoch or record['steps_completed'] != expected_step:
        raise ValueError(f'Progress epoch metadata differs at {path}')
    progress = Progress(snapshot['position'], snapshot['step'], read_json(path / 'rollouts.json')['rows'],
                        record['history'], snapshot['elapsed_seconds'])
    validate_boundary(progress, order, epoch, initial_step)
    restore(path, policy, optimizer)
    return progress
