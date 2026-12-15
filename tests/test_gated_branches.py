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
    torch.manual_seed(631)
    config = Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         eos_token_id=2, pad_token_id=0)
    config._attn_implementation = "eager"
    return LocalRunner(Qwen2ForCausalLM(config), Tokenizer())


def test_gate_up_hybrids_and_feature_cross_term_reconstruct_response(runner):
    ids = [3, 5, 7, 11]
    n = capture_path(runner, ids, 3, 0, 2)
    a = capture_path(runner, ids, 3, 0, 2, upstream_delta=torch.linspace(-.3, .4, 16))
    dg, du = a["gate"]-n["gate"], a["up"]-n["up"]
    gate, up, interaction = dg*n["up"], n["gate"]*du, dg*du
    assert torch.allclose(a["features"]-n["features"], gate+up+interaction, atol=1e-7)
    gate_only = capture_path(runner, ids, 3, 0, 2, gate_restore=a["gate"])
    up_only = capture_path(runner, ids, 3, 0, 2, up_restore=a["up"])
    cross_only = capture_path(runner, ids, 3, 0, 2, feature_response=interaction)
    full = capture_path(runner, ids, 3, 0, 2, gate_restore=a["gate"], up_restore=a["up"])
    assert torch.allclose(gate_only["features"], n["features"]+gate, atol=1e-7)
    assert torch.allclose(up_only["features"], n["features"]+up, atol=1e-7)
    assert torch.allclose(cross_only["features"], n["features"]+interaction, atol=1e-7)
    assert torch.allclose(full["features"], a["features"], atol=1e-7)
    assert torch.allclose(full["middle"], n["middle"], atol=1e-7)


def test_branch_restoration_matches_output_restoration(runner):
    ids = [3, 5, 7, 11]
    n = capture_path(runner, ids, 3, 0, 2)
    delta = torch.linspace(-.3, .4, 16)
    output = capture_path(runner, ids, 3, 0, 2, upstream_delta=delta, mlp_restore=n["mlp_output"])
    branches = capture_path(runner, ids, 3, 0, 2, upstream_delta=delta, gate_restore=n["gate"], up_restore=n["up"])
    assert torch.allclose(branches["logits"], output["logits"], atol=1e-6)
    identity = capture_path(runner, ids, 3, 0, 2, gate_restore=n["gate"], up_restore=n["up"])
    assert torch.equal(identity["logits"], n["logits"])


def test_branch_hooks_fire_once_in_cached_decoding(runner):
    ids = [3, 5, 7, 11]
    n = capture_path(runner, ids, 3, 0, 2)
    target = n["gate"]+.05
    full = capture_path(runner, ids, 3, 0, 2, gate_restore=target)
    with path_hooks(runner, 0, 2, 3, gate_restore=target) as (_, mlp):
        prefix = runner.forward(ids[:3])
        result = runner.forward(ids[3:], past=prefix.past_key_values)
        assert torch.allclose(result.logits[0, -1], full["logits"], atol=1e-6)
        runner.forward([13], past=result.past_key_values)
        assert len(mlp.branch_hooks["gate"].events) == 1
    assert not runner.active_hooks


def test_invalid_branch_patch_cleans_all_hooks(runner):
    with pytest.raises(RuntimeError, match="Invalid intervention"):
        capture_path(runner, [3, 5, 7], 2, 0, 2, gate_restore=torch.ones(31))
    assert not runner.active_hooks
    assert not runner.model.model.layers[2].mlp.act_fn._forward_hooks
    with pytest.raises(ValueError, match="separately"):
        with path_hooks(runner, 0, 2, 2, mlp_response=torch.ones(16), gate_restore=torch.ones(32)):
            pass
