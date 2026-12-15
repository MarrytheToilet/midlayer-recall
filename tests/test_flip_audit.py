"""Fixed-pool, switch, and paired-event regression tests."""

import numpy as np
import pytest

from scripts.audit_flip_foils import select_rivals
from scripts.audit_flip_choices import holm, select
from scripts.audit_flip_switch import outcomes, propose, tune
from scripts.summarize_flip_overlap import overlap_summary


def candidate(start, first, avg, length, correct=False, eos=-0.01):
    return dict(
        scorable=True,
        answer_token_ids=[start] * length,
        token_logprobs=[first],
        ll_mean=avg,
        ll_sum=avg * length,
        em=correct,
        eos_logprob=eos,
    )


def test_foils_exclude_greedy_and_all_correct_starts():
    pool = [
        candidate(1, -0.3, -0.3, 1),
        candidate(2, -3, -1, 4, True),
        candidate(3, -2.99, -0.4, 8, True),
        candidate(4, -5, -0.5, 12),
        candidate(5, -3.1, -1, 4),
        candidate(6, -6, -0.8, 10),
    ]
    item = dict(correct=2, winner=1, foil=4)
    ids, distances = select_rivals(pool, item)
    assert ids == [1, 2, 5, 4, 6, 5]
    assert np.isclose(distances[2], 0.1)
    with pytest.raises(ValueError, match="insufficient"):
        select_rivals(pool[:4], item)


def test_stop_requires_completed_answer_and_brevity_breaks_ties_by_first_token():
    pool = [
        candidate(1, -0.1, -0.1, 2, eos=None),
        candidate(2, -3, -3, 1),
        candidate(3, -2, -2, 1, eos=-5),
        candidate(4, -1, -0.5, 3),
    ]
    result = select(pool)
    assert [result[k] for k in ("prefix", "with_stop", "shortest")] == [
        pool[0],
        pool[3],
        pool[2],
    ]
    with pytest.raises(ValueError, match="Empty"):
        select([])


def test_switch_ties_keep_default_and_budget_only_constrains_validation():
    ll = np.array([[-1.0, -2.0], [-1.0, -2.0], [-1.0, -2.0]])
    probe = np.array([[0.0, 0.75], [0.0, 0.25], [0.1, 0.1]])
    labels = np.array([[0, 1], [1, 0], [1, 0]])
    setting = tune(ll, probe, labels)
    assert (
        setting["budget"] == 0
        and setting["val_gains"] == 1
        and setting["val_losses"] == 0
    )
    pick, diff = propose(ll, probe, setting["weight"])
    choices = np.where(diff > setting["threshold"], pick, 0)
    assert choices.tolist() == [1, 0, 0]
    assert outcomes(labels, choices) == (1, 0)
    assert outcomes(1 - labels, choices) == (0, 1)


def test_overlap_is_distinct_from_discordance():
    rows = [
        dict(question_id=j, lens_cw=[2.0], lens_wf=[-1.0], lens_cf=[1.0], final_cw=-1.0)
        for j in range(4)
    ]
    result = {
        "n_flip": 4,
        "mid_layers": [0],
        "H3": {"mean": 1.0, "margin": 0.5},
        "H6": {"ci90": [0.0, 0.0], "excess": 0.0},
    }
    out = overlap_summary(rows, result, samples=25, seed=1)
    assert out["both_lead"] == out["overlap"] == 4 and out["excess_pp"] == 0
    assert out["other_deficit_p50"] == ""
    with pytest.raises(ValueError, match="eligible"):
        overlap_summary([rows[0]] * 4, result, samples=25, seed=1)


def test_holm_is_monotone_and_bounded():
    adjusted = holm({"a": 0.007, "b": 0.006, "c": 0.9, "d": 0.9})
    assert adjusted == {"a": 0.024, "b": 0.024, "c": 1.0, "d": 1.0}
