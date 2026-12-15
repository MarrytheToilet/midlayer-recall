import pytest

from trace_qa.protocol import (
    answer_metrics, freeze_trivia_rows, likelihood_summary, normalize_answer,
    normalize_trivia_answer, select_candidate, select_d0_indices, split_for_group,
)
from trace_qa.safety import GIB, gpu_budget, guard_model_load


def test_exact_match_is_whole_answer_and_f1_preserves_duplicate_counts():
    assert normalize_answer("The New_York, City!") == "new york city"
    assert answer_metrics("The Paris!", ["Paris"]) == {"em": 1, "f1": 1.0}
    assert answer_metrics("Paris is the capital", ["Paris"])["em"] == 0
    assert answer_metrics("red red blue", ["red blue"])["f1"] == pytest.approx(0.8)


def test_official_triviaqa_punctuation_rule_does_not_change_frozen_grouping():
    assert normalize_answer("U.S.") == "us"
    assert normalize_trivia_answer("U.S.") == "u s"
    assert answer_metrics("U.S.", ["US"])["em"] == 0
    assert answer_metrics("U.S.", ["U S"])["em"] == 1
    assert normalize_trivia_answer("The O’Brian-Park.") == "o brian park"


def test_empty_answers_and_single_token_suffix_are_distinct():
    empty = likelihood_summary([])
    one = likelihood_summary([-3.0])
    assert not empty["scorable"] and empty["ll_mean"] is None
    assert one["scorable"] and one["suffix_length"] == 0 and one["suffix_ll_mean"] is None
    assert select_candidate([empty, empty]) == (0, False)


def test_suffix_selector_falls_back_for_the_whole_question():
    one = likelihood_summary([-1.0])
    two = likelihood_summary([-8.0, -0.01])
    empty = likelihood_summary([])
    assert select_candidate([empty, one, two], "suffix_ll_mean") == (1, True)
    assert select_candidate([likelihood_summary([-1.0, -2.0]), two], "suffix_ll_mean") == (1, False)


def group_in(split):
    return next(f"entity {i}" for i in range(1000) if split_for_group(f"entity {i}") == split)


def source_row(qid, canonical, aliases=(), question=None):
    return {"question_id": qid, "question": question or f"Question {qid}?",
            "answer": {"value": canonical, "aliases": list(aliases)}}


def test_split_groups_and_removes_earlier_alias_conflicts_before_sampling():
    discovery, validation, confirmation = (group_in(s) for s in ("discovery", "validation", "confirmation"))
    rows = [source_row("d", discovery, ["shared alias"]),
            source_row("v", validation, ["validation alias"]),
            source_row("c", confirmation, ["shared alias"]),
            source_row("c2", confirmation), source_row("c2", confirmation),
            source_row("duplicate_question", discovery, question="Question c?"),
            source_row("empty", "the")]
    kept, removed = freeze_trivia_rows(rows)
    assert [row["question_id"] for row in kept["confirmation"]] == [row["question_id"] for row in freeze_trivia_rows(list(reversed(rows)))[0]["confirmation"]]
    assert len(kept["confirmation"]) == 2
    assert not kept["discovery"]
    assert len(kept["validation"]) == 1
    assert {row["reason"] for row in removed} == {"duplicate_id", "duplicate_question", "empty_canonical", "higher_split_alias_overlap"}
    aliases = [{normalize_answer(a) for row in kept[s] for a in row["accepted_answers"]} for s in kept]
    assert all(not left & right for i, left in enumerate(aliases) for right in aliases[i + 1:])


def test_gpu_budget_preserves_reserve_and_caps_allocations():
    assert gpu_budget(22 * GIB, 24 * GIB) == 18 * GIB
    assert gpu_budget(24 * GIB, 24 * GIB) == int(19.2 * GIB)
    assert gpu_budget(5 * GIB, 24 * GIB) == GIB
    assert gpu_budget(2 * GIB, 24 * GIB) == 0
    with pytest.raises(ValueError):
        gpu_budget(GIB, GIB, fraction=2)


def test_no_cuda_refuses_before_loading_weights(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("trace_qa.safety.host_available_bytes", lambda: 40 * GIB)
    with pytest.raises(RuntimeError, match="No CPU fallback"):
        guard_model_load({"weight_bytes": 15 * GIB}, "cuda:0")


def test_host_memory_is_checked_even_when_model_targets_gpu(monkeypatch):
    monkeypatch.setattr("trace_qa.safety.host_available_bytes", lambda: 12 * GIB)
    with pytest.raises(RuntimeError, match="host RAM for weight staging"):
        guard_model_load({"weight_bytes": 14 * GIB}, "cuda:0")


def test_d0_selection_covers_boundaries_and_repeated_answers_without_inference():
    audit = [{"group_id": group, "prefix_stable": True, "prompt_length": 40,
              "canonical_token_ids": tokens} for group, tokens in (
                  ("ordinary", [4, 5]), ("repeat", [3]), ("repeat", [3]),
                  ("long", [7, 8, 9, 10, 11]), ("unique", [14, 15]),
              )]
    selected = select_d0_indices(audit, limit=5)
    assert len(selected) == len(set(selected)) == 5
    assert selected[:2] == [1, 3]
    assert 2 in selected
    audit[4]["prefix_stable"] = False
    assert 4 not in select_d0_indices(audit)
