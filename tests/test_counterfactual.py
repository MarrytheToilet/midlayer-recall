import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa.counterfactual import (Component, candidate_flags, capture_components, choose_foil,
                                     component_hook, evidence, matched_random_delta, score_sequence, score_sequence_incremental)
from trace_qa.runtime import LocalRunner


@pytest.fixture(scope="module")
def runner():
    class Tokenizer:
        pad_token_id, eos_token_id = 0, 2
    torch.set_num_threads(2)
    torch.manual_seed(734)
    config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, eos_token_id=2, pad_token_id=0)
    config._attn_implementation = "eager"
    return LocalRunner(Qwen2ForCausalLM(config), Tokenizer())


def test_scoring_matches_native_teacher_and_counts_stop_once(runner):
    prompt, answer = [3, 7, 11], [17, 29, 37]
    result = score_sequence(runner, prompt, answer)
    assert result["token_logprobs"] == pytest.approx(runner.teacher_logprobs(prompt, answer), abs=1e-5)
    assert result["ll_mean_with_stop"] == pytest.approx((sum(result["token_logprobs"]) + result["stop_logprob"]) / 4)


def test_identity_and_one_position_patch_preserve_cue_probability(runner):
    prompt, answer = [3, 7, 11], [17, 29, 37]
    component = Component(0, "mlp")
    natural = score_sequence(runner, prompt, answer)
    captured = capture_components(runner, prompt, answer[0], [component])[component.key]
    with component_hook(runner, component, len(prompt), torch.ones_like(captured), alpha=0) as zero:
        identity = score_sequence(runner, prompt, answer)
    assert identity == natural and len(zero.events) == 1
    with component_hook(runner, component, len(prompt), -captured, alpha=1) as altered:
        changed = score_sequence(runner, prompt, answer)
    assert changed["token_logprobs"][0] == natural["token_logprobs"][0]
    assert changed["token_logprobs"][1:] != natural["token_logprobs"][1:]
    assert len(altered.events) == 1 and not runner.active_hooks


def test_last_layer_mlp_has_no_teacher_forced_tail_effect(runner):
    prompt, answer = [3, 7, 11], [17, 29, 37, 41]
    component = Component(1, "mlp")
    vector = capture_components(runner, prompt, answer[0], [component])[component.key]
    natural = score_sequence(runner, prompt, answer)
    with component_hook(runner, component, len(prompt), -vector, alpha=1):
        changed = score_sequence(runner, prompt, answer)
    result = evidence(natural, changed)
    assert result["E_tail"] == 0 and result["E_first"] != 0
    assert result["E"] == pytest.approx(result["E_first"] + result["E_tail"])


def test_capture_and_patch_work_for_attention_projection(runner):
    component = Component(0, "attention")
    vector = capture_components(runner, [3, 7], 11, [component])[component.key]
    assert vector.shape == (32,)
    with component_hook(runner, component, 2, -vector, alpha=0.5) as hook:
        runner.generate([3, 7], max_answer_tokens=4, forced_cue=11)
    assert len(hook.events) == 1


def test_full_and_cached_patched_scores_use_the_same_cue_position(runner):
    prompt, answer = [3, 7], [11, 17, 29]
    component = Component(0, "attention")
    vector = capture_components(runner, prompt, answer[0], [component])[component.key]
    with component_hook(runner, component, len(prompt), -vector, alpha=0.5) as full_hook:
        full = score_sequence(runner, prompt, answer)
    with component_hook(runner, component, len(prompt), -vector, alpha=0.5) as cached_hook:
        cached = score_sequence_incremental(runner, prompt, answer)
    assert full["token_logprobs"] == pytest.approx(cached["token_logprobs"], abs=1e-5)
    assert full["stop_logprob"] == pytest.approx(cached["stop_logprob"], abs=1e-5)
    assert cached["prompt_kv_unchanged"]
    assert full_hook.events[0]["local_index"] == len(prompt)
    assert cached_hook.events[0]["local_index"] == 0


def test_random_control_matches_norm_and_empty_suffix_has_zero_evidence():
    delta = torch.tensor([1.0, 2.0, 3.0])
    random = matched_random_delta(delta, 1729)
    assert random.norm().item() == pytest.approx(delta.norm().item())
    assert torch.equal(random, matched_random_delta(delta, 1729))
    one = {"token_logprobs": [-1.0], "stop_logprob": -0.2}
    assert evidence(one, one)["E"] == 0
    assert evidence(one, one)["E_tail_mean"] is None


def test_foil_choice_uses_class_and_length_not_answers():
    recipient = {"question_id": "q", "question": "Who invented it?", "prompt_token_ids": [1] * 10}
    bank = [recipient, {"question_id": "a", "question": "Where is it?", "prompt_token_ids": [1] * 10},
            {"question_id": "b", "question": "Who wrote this?", "prompt_token_ids": [1] * 11},
            {"question_id": "c", "question": "Who won that?", "prompt_token_ids": [1] * 15}]
    assert choose_foil(recipient, bank)["question_id"] == "b"
    bank[2]["accepted_answers"] = ["arbitrary changed label"]
    assert choose_foil(recipient, bank)["question_id"] == "b"


def test_repetition_flags_are_label_free():
    repeated = {"answer_token_ids": [15] * 50, "stop_reason": "length_limit"}
    result = candidate_flags(repeated)
    assert result["repeated_token_run"] and result["repeated_4grams"]
    assert not result["short_answer_eligible"]
