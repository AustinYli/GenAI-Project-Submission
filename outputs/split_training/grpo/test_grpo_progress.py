"""CPU tests for restoring a mid-epoch GRPO optimizer and rollout prefix."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

import grpo_progress as progress


class SmallAdapter(torch.nn.Linear):
    def save_pretrained(self, folder, *, safe_serialization):
        assert safe_serialization
        progress.write_json(folder / 'adapter_config.json', {'fixture': 'linear'})
        save_file(self.state_dict(), folder / 'adapter_model.safetensors')


def update(policy, optimizer):
    optimizer.zero_grad(set_to_none=True)
    sampled = torch.randn(2, 3)
    policy.model(sampled).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return sampled


def restore(path, policy, optimizer):
    policy.model.load_state_dict(load_file(path / 'adapter_model.safetensors'))
    state = torch.load(path / 'resume.pt', weights_only=True, map_location='cpu')
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng_cpu'])
    assert state['rng_gpu'].tolist() == [2]
    for field in progress.MEMORY_FIELDS:
        setattr(policy, field, state[field])


def trial_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(progress, 'OUT', tmp_path)
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda: torch.tensor([2], dtype=torch.uint8))
    path = tmp_path / 'fold_1' / 'lr_5e-06'
    path.mkdir(parents=True)
    order = list(range(10, 20))
    progress.write_json(path / 'design.json', {'train_qids': sorted(order)})
    policy = SimpleNamespace(model=SmallAdapter(3, 1), cadence=1, oom_count=2, sample_size=4,
                             question_batch=1, greedy_batch=8)
    optimizer = torch.optim.AdamW(policy.model.parameters(), lr=5e-6)
    rows = [{'qid': qid, 'dropped': qid == 11} for qid in order[:5]]
    curve = [{'epoch': 2, 'step': 11, 'sampled_qids': order[:5], 'loss': 0.4, 'discarded_varied_groups': 0}]
    return path, order, policy, optimizer, rows, curve


def test_mid_epoch_resume_preserves_next_update(tmp_path, monkeypatch):
    path, order, policy, optimizer, rows, curve = trial_inputs(tmp_path, monkeypatch)
    assert progress.load_progress(path, 2, order, 10, policy, optimizer, restore=restore) is None
    update(policy, optimizer)
    saved_path = progress.save_progress(path, 2, order, 10, 5, 11, rows, curve, 86.5, policy, optimizer)
    (saved_path.parent / 'step_000012_pending_crash').mkdir()
    next_sample = update(policy, optimizer)
    original_weights = {key: value.clone() for key, value in policy.model.state_dict().items()}
    memory_state = {field: getattr(policy, field) for field in progress.MEMORY_FIELDS}
    repeated_policy = SimpleNamespace(model=SmallAdapter(3, 1))
    repeated_optimizer = torch.optim.AdamW(repeated_policy.model.parameters(), lr=5e-6)
    snapshot = progress.load_progress(path, 2, order, 10, repeated_policy, repeated_optimizer, restore=restore)
    assert snapshot == progress.Progress(5, 11, rows, curve, 86.5)
    assert {field: getattr(repeated_policy, field) for field in progress.MEMORY_FIELDS} == memory_state
    assert torch.equal(next_sample, update(repeated_policy, repeated_optimizer))
    assert all(torch.equal(weight, repeated_policy.model.state_dict()[key]) for key, weight in original_weights.items())


def test_refuses_incomplete_and_modified_snapshots(tmp_path, monkeypatch):
    path, order, policy, optimizer, rows, curve = trial_inputs(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='four-group'):
        progress.save_progress(path, 2, order, 10, 5, 11, [{**row, 'dropped': False} for row in rows],
                               curve, 86.5, policy, optimizer)
    saved_path = progress.save_progress(path, 2, order, 10, 5, 11, rows, curve, 86.5, policy, optimizer)
    assert saved_path == path / 'progress' / 'epoch_2' / 'step_000011'
    with pytest.raises(FileExistsError):
        progress.save_progress(path, 2, order, 10, 5, 11, rows, curve, 86.5, policy, optimizer)
    with pytest.raises(ValueError, match='identity or fingerprint'):
        progress.load_progress(path, 2, list(reversed(order)), 10, policy, optimizer, restore=restore)
    (saved_path / 'rollouts.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='identity or fingerprint'):
        progress.load_progress(path, 2, order, 10, policy, optimizer, restore=restore)
