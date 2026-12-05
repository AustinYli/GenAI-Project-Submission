"""CPU checks for the grouped reranker objectives and the frozen reference head."""

import torch
from torch.nn import functional as F

from stage1_train import attach_lora, bt_loss, dpo_loss


def test_dpo_subtracts_each_reference_before_ranking():
    scores = torch.tensor([[3., 1., 2., -1., 4.], [0., 2., 3., 7., 5.]], requires_grad=True)
    refs = torch.tensor([[1., 3., 0., 1., 0.], [1., 0., -1., 0., 4.]], requires_grad=True)
    margins = torch.tensor([[4., 0., 4., -2.], [-3., -5., -8., -2.]])
    for beta in (0.1, 1.0):
        loss = dpo_loss(scores, refs, beta)
        torch.testing.assert_close(loss, F.softplus(-beta * margins).mean())
    loss.backward()
    assert refs.grad is None
    assert (scores.grad[:, 0] < 0).all() and (scores.grad[:, 1:] > 0).all()
    torch.testing.assert_close(dpo_loss(scores, scores, 0.1), torch.tensor(2.).log())


def test_bt_scores_all_four_negatives_without_a_reference():
    scores = torch.tensor([[2., 3., 5., -2., 0.], [7., 2., 7., 6., 7.]])
    expected = F.softplus(torch.tensor([[1., 3., -4., -2.], [-5., 0., -1., 0.]])).mean()
    torch.testing.assert_close(bt_loss(scores), expected)
    torch.testing.assert_close(bt_loss(scores), dpo_loss(scores, torch.zeros_like(scores), 1.0))
    torch.testing.assert_close(bt_loss(scores + torch.tensor([[10.], [-5.]])), expected)


def test_disabling_lora_restores_the_original_classifier():
    from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification

    config = XLMRobertaConfig(vocab_size=16, hidden_size=8, intermediate_size=12, num_attention_heads=2,
                              num_hidden_layers=1, num_labels=1, max_position_embeddings=24)
    base = XLMRobertaForSequenceClassification(config).eval()
    tokens = {'input_ids': torch.tensor([[0, 7, 2, 2, 6, 2]]), 'attention_mask': torch.ones(1, 6, dtype=torch.long)}
    with torch.no_grad():
        reference = base(**tokens).logits.clone()
        adapted = attach_lora(base).eval()
        trainable_names = [name for name, param in adapted.named_parameters() if param.requires_grad]
        assert sum('lora_' in name for name in trainable_names) == 12
        assert sum('classifier.modules_to_save.' in name for name in trainable_names) == 4
        adapted.classifier.modules_to_save['default'].out_proj.bias.add_(2)
        torch.testing.assert_close(adapted(**tokens).logits, reference + 2)
        with adapted.disable_adapter():
            torch.testing.assert_close(adapted(**tokens).logits, reference, atol=0, rtol=0)
