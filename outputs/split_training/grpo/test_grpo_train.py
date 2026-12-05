import pytest
import torch

from grpo_train import DENOMINATOR, Completion, DynamicBatch, advantages, run_epoch, token_loss


def test_advantages_are_standardized_within_eight_draws():
    assert advantages([2] * 8) == [0] * 8
    normalized = advantages([1, 3] * 4)
    assert normalized == pytest.approx([-1 / 1.000001, 1 / 1.000001] * 4)
    with pytest.raises(ValueError):
        advantages([1, 2])


def test_token_normalization_and_clipped_surrogate():
    old = torch.zeros(3, requires_grad=True)
    logps = torch.tensor([1.5, 1.0, 0.5]).log().requires_grad_()
    loss = token_loss(logps, old, 2, mask=torch.tensor([1, 1, 0]))
    assert loss.item() == pytest.approx(-2 * (1.2 + 1) / DENOMINATOR)
    loss.backward()
    assert logps.grad.tolist() == pytest.approx([0, -2 / DENOMINATOR, 0])
    assert old.grad is None
    assert token_loss(torch.tensor([0.5]).log(), torch.zeros(1), -2).item() == pytest.approx(1.6 / DENOMINATOR)


def test_dynamic_batch_drops_uniform_groups_without_filling_a_slot():
    batch = DynamicBatch()
    outputs = [Completion([1], 'text')] * 8
    batch.add(0, outputs, [0] * 8)
    assert batch.needed == 4 and batch.dropped == 1
    for qid in range(1, 5):
        batch.add(qid, outputs, [0, 1] * 4)
    assert batch.needed == 0 and [group[0] for group in batch.groups] == [1, 2, 3, 4]


def test_epoch_uses_current_policy_and_only_updates_complete_groups():
    class FakePolicy:
        updates = 0

        def generate(self, qids, n):
            return qids, [[Completion([1], str(self.updates)) for _ in range(n)] for qid in qids]

        def update(self, batch, optimizer, step):
            assert batch.needed == 0
            assert {output.text for _, completions, _ in batch.groups for output in completions} == {str(self.updates)}
            self.updates += 1
            assert step == self.updates
            return 0

    class FakeReward:
        def score_gold_count(self, qids, completions):
            return [[{'reward': i % 2 if qid else 1, 'invalid': False, 'subquestions': ['line']}
                     for i, text in enumerate(outputs)] for qid, outputs in zip(qids, completions, strict=True)]

    model = FakePolicy()
    all_rows, curve, steps = run_epoch(model, FakeReward(), None, list(range(7)), 1, 0)
    assert steps == model.updates == 1
    assert sorted(row['qid'] for row in all_rows) == list(range(7))
    assert sum(row['dropped'] for row in all_rows) == 1
    assert curve[-1]['discarded_varied_groups'] == 2
