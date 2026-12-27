import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from trace_qa.popqa_decoys import (
    contrast, draw_indices, layers, matches, relation_bank, three_shot, uniform_pass,
)


def test_sampling_matches_full_enumeration_and_strict_ties():
    # A tied rival makes the hard-decoy test fail.
    scores = [0, 0.5, 1, 1, 1.5]
    for k in [1, 2, 3, 5]:
        cases = list(itertools.combinations(scores, k))
        expected = sum(max(x) < 1 for x in cases) / len(cases)
        assert uniform_pass(2, len(scores), k) == expected
    with pytest.raises(ValueError):
        uniform_pass(1, 2, 3)


def test_masks_and_alias_boundaries():
    assert matches("The third: a U.S. town.", ["U S Town"])
    assert not matches("Belarus", ["Rus"])
    assert not matches("", ["A"])
    rows = [
        {"relation": "x", "canonical_answer": "China"},
        {"relation": "x", "accepted_answers": ["Canada", "CAN"]},
        {"relation": "y", "canonical_answer": "France"},
    ]
    assert relation_bank(rows, lambda x: x[0]) == {"x": {"C"}, "y": {"F"}}


def test_read_band_and_separate_peaks():
    assert layers(36, [.4, .9]) == list(range(15, 33))
    assert layers(10, [.4, .9]) == [4, 5, 6, 7, 8, 9]
    # Correct wins at its own peak. The decoy peaks at a different layer.
    scores = np.array([[-1, -3], [-1.5, -0.5]])
    assert scores[0, 0] > scores[0, 1]
    assert scores[:, 0].max() < scores[:, 1].max()
    assert scores[:, 0].mean() > scores[:, 1].mean()


def test_discordance_and_sham_redraw_identity():
    a = np.array([.5, .1, 1, 0])
    b = np.array([.5, .8, 0, 1])
    x = contrast(a, b)
    np.testing.assert_allclose(x[:, 3] - x[:, 4], x[:, 2])
    np.testing.assert_allclose(x[:, 5] - x[:, 6:8].mean(1), (a - b) ** 2)
    assert x[0, 5] == .5
    assert x[0, 2] == 0


def test_demo_split_and_nested_fixed_draws():
    cfg = json.loads(Path("configs/popqa_decoys_20261227.json").read_text())
    rows = [dict(question_id=str(i), question="q", relation=str(i), accepted_answers=["abc"])
            for i in range(2003)]
    prefix, ids = three_shot(rows, cfg)
    assert ids == ["2000", "2001", "2002"]
    assert prefix.count("Answer: abc") == 3
    d = draw_indices(20, 7, "qid", "same")
    assert d == draw_indices(20, 7, "qid", "same")
    assert len(d) == len(set(d)) == 8
    assert d != draw_indices(20, 7, "qid", "relation")


def test_final_score_diagnostics():
    from trace_qa.popqa_matching import disjoint_matched, strongest_expected

    values = [3, 1, 0, -1, -2, 2, 1, -0.1, -2]
    for k in (1, 2, 8, 9):
        means = [max(x) for x in itertools.combinations(values, k)]
        assert strongest_expected(values, k) == pytest.approx(np.mean(means))
    a, b = disjoint_matched([0, 1, 2, 3, 4], [5, 6, 7, 8], values, .25)
    assert a == [1, 2, 4] and b == [6, 7, 8]
    with pytest.raises(ValueError):
        disjoint_matched([0], [0], values, .25)


def test_nearest_score_match_preserves_cardinality():
    from trace_qa.popqa_matching import nearest_disjoint

    scores = [3, 2.75, 1, 0.7, 0.25, 2.8, 0.7, 0.4]
    a, b = nearest_disjoint([0, 1, 2, 3, 4], [5, 6, 7], scores, 0.4)
    assert set(zip(a, b)) == {(1, 5), (3, 6), (4, 7)}
    a, b = nearest_disjoint([2, 3], [6, 7], scores, 0.4)
    assert set(zip(a, b)) == {(2, 6), (3, 7)}
