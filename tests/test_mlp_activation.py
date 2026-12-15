import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa.counterfactual import Component, component_hook, mlp_activation_hook
from trace_qa.runtime import LocalRunner


@pytest.fixture
def runner():
    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2
    torch.set_num_threads(2)
    torch.manual_seed(1031)
    config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, eos_token_id=2, pad_token_id=0)
    config._attn_implementation = "eager"
    return LocalRunner(Qwen2ForCausalLM(config), Tokenizer())


def test_sparse_feature_patch_matches_projected_output_and_cache(runner):
    ids = [3, 5, 7, 11]
    delta = torch.zeros(32)
    delta[[2, 13, 21]] = torch.tensor([0.2, -0.3, 0.4])
    projected = runner.model.model.layers[1].mlp.down_proj(delta)
    with mlp_activation_hook(runner, 1, 3, delta) as hook:
        full = runner.forward(ids, use_cache=False).logits
        assert torch.count_nonzero(hook.after - hook.before) == 3
        assert len(hook.events) == 1
    with component_hook(runner, Component(1, "mlp"), 3, projected):
        output = runner.forward(ids, use_cache=False).logits
    assert torch.allclose(full, output, atol=1e-6)
    assert torch.equal(full[:, :3], runner.forward(ids, use_cache=False).logits[:, :3])
    with mlp_activation_hook(runner, 1, 3, delta) as hook:
        prefix = runner.forward(ids[:3])
        assert not hook.events
        cached = runner.forward(ids[3:], past=prefix.past_key_values)
        assert torch.allclose(cached.logits[:, -1], full[:, -1], atol=1e-6)
        runner.forward([13], past=cached.past_key_values)
        assert len(hook.events) == 1
    assert not runner.active_hooks


def test_feature_noop_and_zero_alpha_preserve_logits(runner):
    ids = [3, 5, 7]
    original = runner.forward(ids, use_cache=False).logits
    for delta, alpha in ((None, 0.5), (torch.ones(32), 0.0)):
        with mlp_activation_hook(runner, 0, 2, delta, alpha):
            actual = runner.forward(ids, use_cache=False).logits
        assert torch.equal(original, actual)


def test_feature_hook_cleanup_after_invalid_delta(runner):
    module = runner.model.model.layers[0].mlp.down_proj
    with pytest.raises(RuntimeError, match="Invalid intervention"):
        with mlp_activation_hook(runner, 0, 1, torch.ones(31)):
            runner.forward([3, 5], use_cache=False)
    assert not module._forward_pre_hooks
    assert not runner.active_hooks
