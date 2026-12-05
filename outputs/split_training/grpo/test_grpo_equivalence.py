"""CPU checks for the GRPO fast-path diagnostics."""

from copy import deepcopy

import pytest
import torch
from peft import get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpo_equivalence import (UnsupportedSharedPrompt, generate_with_shared_prefix, gradient_errors, group_forward,
                              prefix_inputs, shared_prompt)
from hybrid_claims.split_training_dpo import build_lora_config


@pytest.fixture(scope='module')
def tiny_model():
    torch.manual_seed(13)
    config = Qwen2Config(vocab_size=61, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                         pad_token_id=0, eos_token_id=None, bos_token_id=1)
    model = Qwen2ForCausalLM(config)
    return model.eval()


def test_prefill_preserves_active_tokens_and_width():
    prompts = torch.tensor([[0, 0, 1, 6, 8, 9], [0, 1, 6, 7, 9, 8], [1, 6, 2, 3, 4, 5]])
    mask = prompts.ne(0).long()
    prefix, packed, packed_mask = prefix_inputs(prompts, mask, 2)
    assert prefix.tolist() == [[1, 6]]
    assert packed.shape == prompts.shape
    assert packed.tolist() == [[1, 6, 0, 0, 8, 9], [1, 6, 0, 7, 9, 8], [1, 6, 2, 3, 4, 5]]
    for original, old_mask, updated, new_mask in zip(prompts, mask, packed, packed_mask, strict=True):
        assert original[old_mask.bool()].tolist() == updated[new_mask.bool()].tolist()
    with pytest.raises(ValueError, match='identical prefix'):
        prefix_inputs(prompts, mask, 3)


@pytest.mark.parametrize('draws', [1, 8])
def test_cached_generation_matches_plain_with_left_padding(tiny_model, draws):
    prompts = torch.tensor([[0, 0, 1, 6, 8, 9], [0, 1, 6, 7, 9, 8], [1, 6, 2, 3, 4, 5]])
    mask = prompts.ne(0).long()
    config = deepcopy(tiny_model.generation_config)
    config.max_new_tokens = 5
    config.num_return_sequences = draws
    config.do_sample = draws > 1
    config.temperature = 0.8 if config.do_sample else None
    config.top_p = 0.95 if config.do_sample else None
    config.top_k = 0 if config.do_sample else None
    torch.manual_seed(13)
    expected = tiny_model.generate(input_ids=prompts, attention_mask=mask, generation_config=config)
    torch.manual_seed(13)
    found = generate_with_shared_prefix(tiny_model, prompts, mask, generation_config=config, prefix_length=2)
    assert torch.equal(expected, found)


def test_shared_prompt_gradients_and_checkpointing(tiny_model):
    lora = build_lora_config()
    lora.lora_dropout = 0.0
    model = get_peft_model(deepcopy(tiny_model), lora).train()
    prompt = torch.tensor([[1, 6, 3, 7, 2, 9]])
    completions = [torch.tensor([[6, 7, 8, 9]]), torch.tensor([[16, 17, 18]]), torch.tensor([[4, 5]])]
    comparison = gradient_errors(group_forward(model, prompt, completions, shared=False),
                                 group_forward(model, prompt, completions, shared=True))
    assert comparison['max_logp_abs_error'] < 1e-5
    assert comparison['relative_lora_gradient_error'] < 1e-5
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    with pytest.raises(UnsupportedSharedPrompt, match='Gradient checkpointing'):
        shared_prompt(model, prompt)
