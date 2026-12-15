import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa.hidden import capture_batch_states, capture_states, pair_binding, residual_stages, shared_head_readout
from trace_qa.runtime import LocalRunner


@pytest.fixture
def runner():
    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2
    torch.set_num_threads(2)
    torch.manual_seed(241)
    config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, eos_token_id=2, pad_token_id=0)
    config._attn_implementation = "eager"
    return LocalRunner(Qwen2ForCausalLM(config), Tokenizer())


def test_capture_reconstructs_decoder_and_preserves_outputs(runner):
    ids = [3, 7, 11, 17]
    baseline = runner.forward(ids, use_cache=False).logits
    captured = capture_states(runner, ids, [2, 3])
    assert captured["states"].shape == (2, 3, 4, 32)
    assert captured["last_logits"] == pytest.approx(baseline[0, -1].tolist(), abs=1e-6)
    assert not runner.active_hooks
    stages = residual_stages(captured["embedding"][-1], captured["states"][-1])
    readout = shared_head_readout(runner, stages, [29, 37], [29])
    assert readout["logits"][-1] == pytest.approx(baseline[0, -1, [29, 37]].tolist(), abs=1e-6)
    assert readout["target_ranks"]["29"][-1] == 1 + int((baseline[0, -1] > baseline[0, -1, 29]).sum())


def test_pre_cue_hidden_state_is_independent_of_future_candidate(runner):
    a = capture_states(runner, [3, 7, 11], [1, 2])
    b = capture_states(runner, [3, 7, 29], [1, 2])
    assert torch.equal(a["states"][0], b["states"][0])
    assert not torch.equal(a["states"][1], b["states"][1])


def test_binding_cancels_common_token_preference():
    first = pair_binding(4, 2)
    second = pair_binding(14, 12)
    assert first["binding"] == second["binding"] == 1
    assert first["shared_preference"] == 3 and second["shared_preference"] == 13
    assert pair_binding(3, -2)["binding"] > abs(pair_binding(3, -2)["shared_preference"])


def test_capture_removes_hooks_on_invalid_shape(runner):
    with pytest.raises(ValueError):
        capture_states(runner, [3, 7], [2])
    assert not runner.model.model.layers[0]._forward_hooks


def test_batched_capture_tracks_actual_positions_through_left_padding(runner):
    sequences,positions = [[3,7],[11,17,29,37]],[[1],[1,3]]
    batched = capture_batch_states(runner,sequences,positions)
    for row in range(2):
        single = capture_states(runner,sequences[row],positions[row])
        assert torch.allclose(batched[row]["states"],single["states"],atol=1e-6)
        assert torch.allclose(batched[row]["last_logits"],single["last_logits"],atol=1e-6)
