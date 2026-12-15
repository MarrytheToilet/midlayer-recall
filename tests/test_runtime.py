import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa.d0 import cache_check, check_batch, hf_greedy
from trace_qa.runtime import CueHook, LocalRunner


class FixtureTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    all_special_ids = [0, 1, 2]

    def apply_chat_template(self, messages, **kwargs):
        return "system:" + messages[0]["content"] + "\nuser:" + messages[1]["content"] + "\nassistant:"

    def encode(self, text, **kwargs):
        return [ord(char) % 100 + 3 for char in text]

    def decode(self, tokens, **kwargs):
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        return "".join(alphabet[(token - 3) % len(alphabet)] for token in tokens)

    def __len__(self):
        return 120


@pytest.fixture(scope="module")
def runner():
    torch.set_num_threads(2)
    torch.manual_seed(1234)
    config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                         eos_token_id=2, pad_token_id=0, attention_dropout=0.0)
    config._attn_implementation = "eager"
    return LocalRunner(Qwen2ForCausalLM(config), FixtureTokenizer())


def test_zero_hook_changes_only_valid_cue_once_and_is_removed():
    module = torch.nn.Identity()
    hook = CueHook(module, [1, 0], mode="zero")
    hook.positions = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 2]])
    hook.valid = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]], dtype=torch.bool)
    source = torch.ones((2, 4, 3))
    try:
        output = module(source)
        expected = source.clone()
        expected[0, 1] = 0
        expected[1, 1] = 0
        assert torch.equal(output, expected)
        assert torch.equal(module(source), source)
        assert len(hook.events) == 2
    finally:
        hook.close()
    assert torch.equal(module(source), source)


def test_independent_generate_teacher_and_incremental_cache_agree(runner):
    prompt = [5, 13, 8, 17]
    generated = runner.generate(prompt, max_answer_tokens=8)
    assert generated.answer_token_ids == hf_greedy(runner, prompt, 8)
    assert runner.teacher_logprobs(prompt, generated.answer_token_ids) == pytest.approx(generated.token_logprobs, abs=1e-5)
    assert runner.full_teacher_logprobs(prompt, generated.answer_token_ids) == pytest.approx(generated.token_logprobs, abs=1e-5)
    if generated.answer_token_ids:
        cue = generated.answer_token_ids[0]
        assert runner.generate(prompt, 8, forced_cue=cue).answer_token_ids == generated.answer_token_ids
        assert cache_check(runner, prompt, cue, 1e-5)["passed"]


def test_native_teacher_forcing_scores_unprocessed_probabilities_for_arbitrary_answers(runner):
    prompt, answer = [3, 8, 17], [11, 29, 57]
    native = runner.teacher_logprobs(prompt, answer)
    full = runner.full_teacher_logprobs(prompt, answer)
    assert native == pytest.approx(full, abs=1e-5)
    # Forced-token masks would give log-probability zero; raw probabilities must not.
    assert all(logprob < -0.1 for logprob in native)


@pytest.mark.parametrize("kind", ["attention", "mlp"])
@pytest.mark.parametrize("mode", ["noop", "identity"])
def test_component_hooks_run_once_at_effective_cue_position(runner, kind, mode):
    prompt = [3, 5, 8, 13]
    base = runner.generate(prompt, 6, forced_cue=17)
    with runner.cue_hook(0, kind, [len(prompt)], mode) as hook:
        actual = runner.generate(prompt, 6, forced_cue=17)
    assert actual.answer_token_ids == base.answer_token_ids
    assert actual.token_logprobs == base.token_logprobs
    assert hook.events == [{"row": 0, "local_index": 0, "position": 4, "call": 2}]
    assert hook.calls > 2
    assert not runner.active_hooks


def test_forced_eos_and_empty_teacher_input(runner):
    result = runner.generate([5, 9, 10], 6, forced_cue=2)
    assert result.answer_token_ids == []
    assert result.asdict()["scorable"] is False
    assert result.stop_reason == "eos" and result.eos_logprob is not None
    assert runner.teacher_logprobs([5, 9, 10], []) == []


def test_nonzero_component_intervention_changes_cue_readout_only_after_prompt(runner):
    sequence = [3, 5, 8, 13, 17, 19]
    baseline = runner.forward(sequence, use_cache=False).logits.detach()
    with runner.cue_hook(0, "mlp", [4], "zero") as hook:
        altered = runner.forward(sequence, use_cache=False).logits.detach()
    assert torch.equal(baseline[:, :4], altered[:, :4])
    assert not torch.equal(baseline[:, 4], altered[:, 4])
    assert hook.events == [{"row": 0, "local_index": 4, "position": 4, "call": 1}]


def test_batch_padding_positions_and_single_forward_equivalence(runner):
    rows = [{"question": "Short?", "canonical_answer": "Long answer"},
            {"question": "A much longer question?", "canonical_answer": "X"}]
    result = check_batch(runner, rows, tolerance=1e-5)
    assert result["passed"]
    assert result["physical_cue_indices"][0] != result["physical_cue_indices"][1]


def test_char36_excludes_special_and_padded_vocabulary_tokens(runner):
    cues = runner.char36_cues([3, 9, 10])
    assert set(cues) == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    assert all(3 <= token < len(runner.tokenizer) for token in cues.values())
    assert all(runner.tokenizer.decode([token]).lstrip().upper().startswith(char) for char, token in cues.items())


def test_prompt_limit_fails_without_truncating(runner):
    with pytest.raises(ValueError, match="no truncation"):
        runner.prompt("x" * 1100)
