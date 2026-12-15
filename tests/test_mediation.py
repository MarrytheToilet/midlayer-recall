import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa.mediation import capture_path, path_hooks
from trace_qa.runtime import LocalRunner


@pytest.fixture
def runner():
    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2
    torch.set_num_threads(2)
    torch.manual_seed(731)
    config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         eos_token_id=2, pad_token_id=0)
    config._attn_implementation = "eager"
    return LocalRunner(Qwen2ForCausalLM(config), Tokenizer())


def test_mlp_restoration_and_response_reconstruct_crossed_paths(runner):
    ids = [3, 5, 7, 11]
    natural = capture_path(runner, ids, 3, 0, 2)
    donor = capture_path(runner, [13, 17, 19, 11], 3, 0, 2)
    delta = donor["attention_before"]-natural["attention_before"]
    changed = capture_path(runner, ids, 3, 0, 2, upstream_delta=delta)
    response = changed["mlp_before"]-natural["mlp_before"]
    restored = capture_path(runner, ids, 3, 0, 2, upstream_delta=delta, mlp_restore=natural["mlp_before"])
    isolated = capture_path(runner, ids, 3, 0, 2, mlp_response=response)
    assert torch.equal(restored["middle"], changed["middle"])
    assert torch.allclose(restored["mlp_output"], natural["mlp_output"], atol=1e-7)
    assert torch.equal(isolated["middle"], natural["middle"])
    assert torch.allclose(isolated["mlp_output"], changed["mlp_output"], atol=1e-7)
    assert torch.allclose(changed["residual"]-natural["residual"],
                          restored["residual"]-natural["residual"]+isolated["residual"]-natural["residual"], atol=1e-6)
    for result in (natural, changed, restored, isolated):
        actual = runner.model.lm_head(runner.model.model.norm(result["residual"]))
        assert torch.allclose(actual, result["logits"], atol=1e-6)
    assert not runner.active_hooks


def test_path_noop_and_cached_layout_are_consistent(runner):
    ids = [3, 5, 7, 11]
    natural = capture_path(runner, ids, 3, 0, 2)
    identity = capture_path(runner, ids, 3, 0, 2, upstream_delta=torch.ones(16), upstream_alpha=0,
                            mlp_restore=natural["mlp_before"])
    assert torch.equal(identity["logits"], natural["logits"])
    delta = torch.linspace(-.2, .2, 16)
    full = capture_path(runner, ids, 3, 0, 2, upstream_delta=delta)
    with path_hooks(runner, 0, 2, 3, upstream_delta=delta) as (attention, mlp):
        prefix = runner.forward(ids[:3])
        assert not attention.events and not mlp.events
        result = runner.forward(ids[3:], past=prefix.past_key_values)
        assert torch.allclose(full["logits"], result.logits[0, -1], atol=1e-6)
        runner.forward([13], past=result.past_key_values)
        assert len(attention.events) == len(mlp.events) == 1


def test_path_capture_cleans_up_on_invalid_patch(runner):
    with pytest.raises(RuntimeError, match="Invalid intervention"):
        capture_path(runner, [3, 5, 7], 2, 0, 2, mlp_response=torch.ones(15))
    assert not runner.active_hooks
    assert not runner.model.model.layers[0].self_attn.o_proj._forward_hooks
    assert not runner.model.model.layers[2].post_attention_layernorm._forward_pre_hooks
