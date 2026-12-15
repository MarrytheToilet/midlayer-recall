import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from trace_qa.local_causal import capture
from trace_qa.review_probes import channel_geometry
from trace_qa.runtime import LocalRunner
from trace_qa.scaling import binding_geometry, effective_trace, response_record


def models():
    options = dict(vocab_size=40, hidden_size=12, intermediate_size=19, num_hidden_layers=3,
                   num_attention_heads=3, num_key_value_heads=1)
    torch.manual_seed(53)
    return [Qwen3ForCausalLM(Qwen3Config(**options)).double().eval(),
            LlamaForCausalLM(LlamaConfig(**options)).double().eval()]


def test_bounded_trace_agrees_with_full_operator_geometry_for_both_families():
    for model in models():
        block = model.model.layers[-1]
        x = torch.randn(4, 12, dtype=torch.double)
        p = torch.randn_like(x)
        expected = channel_geometry(block, x, p)["trace"]
        torch.testing.assert_close(effective_trace(block, x), expected, atol=1e-11, rtol=1e-10)


def test_finite_scale_measurements_match_position_scoped_forward_response():
    for model in models():
        runner = LocalRunner(model, None)
        native = capture(runner, [2, 3, 4], 0)
        p = model.model.norm.weight * (model.lm_head.weight[7] - model.lm_head.weight[8])
        delta = torch.randn(12, dtype=torch.double) * .03
        record, axis, vectors = response_record(model.model.layers[-1], native["x"], delta, p,
                                                model.model.norm.variance_epsilon)
        shifted = capture(runner, [2, 3, 4], 0, middle_delta=axis)
        torch.testing.assert_close(shifted["m"] - native["m"], vectors["axis"], atol=1e-11, rtol=1e-10)
        numerator = float(p @ (shifted["m"] - native["m"]))
        denominator = float(p @ (shifted["x"] - native["x"]))
        assert abs(record["finite_gain"] - numerator / denominator) < 1e-10
        assert record["counteraction"] == (numerator * denominator < 0)
        assert not runner.active_hooks


def test_hidden_geometry_binding_is_the_same_two_logit_contrasts():
    for model in models():
        runner = LocalRunner(model, None)
        left = capture(runner, [2, 3, 4], 0)
        right = capture(runner, [5, 6, 4], 0)
        p = model.model.norm.weight * (model.lm_head.weight[7] - model.lm_head.weight[8])
        value = binding_geometry(left, right, p, model.model.norm.variance_epsilon)
        t_left = float(left["logits"][8] - left["logits"][7])
        t_right = float(right["logits"][8] - right["logits"][7])
        # capture intentionally exports logits in FP32 even for this FP64 toy model.
        assert abs(value["binding"] - (t_left - t_right) / 2) < 1e-7
        assert abs(value["preference"] - (t_left + t_right) / 2) < 1e-7
        assert len(value["unit_state_distances"]) == 3
