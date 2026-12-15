import pytest

from trace_qa.e1 import CHARACTERS, clean_exclusion_reasons, evaluate_pool, generate_pool, summarize
from trace_qa.protocol import likelihood_summary
from trace_qa.runtime import Generation


def candidate(text, logprobs, ids=None):
    return {"text": text, "answer_token_ids": ids if ids is not None else list(range(10, 10 + len(logprobs))),
            "token_logprobs": logprobs, **likelihood_summary(logprobs), "sources": []}


def test_correct_candidate_loses_to_native_error_and_enters_H_clean():
    pool = [candidate("London", [-0.1, -0.1]), candidate("Paris", [-2.0, -2.0])]
    result = evaluate_pool(pool, ["Paris"])
    assert result["covered"] and result["H"] and result["H_clean"]
    assert result["selection"]["ll_mean"]["index"] == 0
    assert result["best_correct_index"] == 1
    assert result["native_minus_best_correct_ll_mean"] == pytest.approx(1.9)


def test_gold_success_cannot_create_ordinary_pool_coverage():
    pool = [candidate("London", [-1.0]), candidate("Berlin", [-2.0])]
    gold = candidate("Paris", [-3.0])
    result = evaluate_pool(pool, ["Paris"], gold)
    assert gold["em"] == 1
    assert not result["covered"] and not result["H"]
    assert len(pool) == 2


def test_total_and_mean_LL_disagree_and_suffix_falls_back_question_wide():
    pool = [candidate("Paris", [-2.0]), candidate("London", [-0.5] * 5)]
    result = evaluate_pool(pool, ["Paris"])
    assert result["selection"]["ll_sum"]["em"] == 1
    assert result["selection"]["ll_mean"]["em"] == 0
    assert result["selection"]["suffix_ll_mean"]["fallback"]
    assert result["selection"]["suffix_ll_mean"]["index"] == 1
    assert result["ll_wrong_outside_H"] and not result["H"]


def test_clean_filter_preserves_raw_H_and_checks_whole_word_boundaries():
    pool = [candidate("Paris; London", [-0.1, -0.1]), candidate("Paris", [-3.0])]
    result = evaluate_pool(pool, ["Paris"])
    assert result["H"] and not result["H_clean"]
    assert set(result["H_clean_exclusion_reasons"]) == {"semicolon_separated", "contains_accepted_answer_phrase"}
    assert clean_exclusion_reasons(candidate("Yorkshire", [-1.0]), ["York"]) == []
    assert "contains_accepted_answer_phrase" in clean_exclusion_reasons(candidate("York city", [-1.0]), ["York"])


def test_empty_eos_is_never_a_correct_pool_candidate():
    pool = [candidate("", []), candidate("London", [-2.0])]
    result = evaluate_pool(pool, ["Paris", "the"])
    assert not result["covered"] and pool[0]["em"] == 0
    assert result["selection"]["ll_mean"]["index"] == 1


def test_raw_token_deduplication_preserves_different_tokens_for_same_text():
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return "Paris"

    class Runner:
        tokenizer = Tokenizer()

        def char36_cues(self, prompt):
            return {char: 999 + i for i, char in enumerate(CHARACTERS)}

        def generate(self, prompt, budget, forced_cue=None):
            return Generation([999 if forced_cue is None else forced_cue], [-1.0], "eos", 2, -0.1)

    pool, cues, cost = generate_pool(Runner(), [3, 8], 50)
    assert len(pool) == 36 and len(pool[0]["sources"]) == 2
    assert len({tuple(c["answer_token_ids"]) for c in pool}) == 36
    assert len({c["text"] for c in pool}) == 1
    assert len(cues) == 36 and cost["pool_generation_calls"] == 37


def test_summary_uses_question_denominators_and_paired_cluster_bootstrap():
    rows = []
    for i, (native, correct) in enumerate((("London", "Paris"), ("Paris", "Paris"), ("Berlin", "Paris"))):
        pool = [candidate(native, [-1.0, -1.0]), candidate(correct, [-3.0, -3.0])]
        evaluation = evaluate_pool(pool, ["Paris"])
        rows.append({"question_id": str(i), "group_id": "shared" if i < 2 else "other",
                     "candidates": pool, "evaluation": evaluation, "gold_cue_diagnostic": None})
    summary = summarize(rows, bootstrap_samples=300)
    assert summary["metrics"]["greedy"]["correct"] == 1
    assert summary["metrics"]["oracle"]["correct"] == 3
    assert summary["metrics"]["oracle"]["denominator"] == 3
    assert summary["counts"]["H"] == 2 and summary["counts"]["H_clean"] == 2
    assert summary["bootstrap"]["clusters"] == 2
    assert summary["metrics"]["gold_cue"]["accuracy"] is None
    assert summary["metrics"]["ll_mean"]["paired_vs_greedy"]["accuracy_difference"] == 0
