"""Checks for the flip paper's denominators, timing, pairing and print layout."""

import json

import numpy as np
import pytest

from trace_qa.flip_figures import (
    EDIT_KEYS, Plate, lead_profile, matched_indices, recoveries, training_plane, writing_profile,
)


def test_exclusive_leads_use_all_flips_and_midband_mean(tmp_path):
    rows = [{"group": "flip", "lens_cw": c, "lens_wf": wf} for c, wf in [
        ([2, -1], [1, 1]), ([1, 1], [-1, -1]), ([-1, -1], [2, 2])]]
    (tmp_path / "trace_validation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    by_layer, mid = lead_profile({"run": tmp_path, "split": "validation", "n_flip": 3,
                                  "mid_layers": [0, 1], "H6": {"excess": 1 / 3}})
    np.testing.assert_allclose(by_layer, [[100 / 3, 0], [0, 0]])
    np.testing.assert_allclose(mid, [100 / 3, 0])


def test_attribution_keeps_sign_and_embedding(tmp_path):
    row = {"group": "flip", "final_cw": -4, "dla_embed_cw": 1,
           "dla_attn_cw": [1, -2], "dla_mlp_cw": [-3, -1], "lens_cw": [-2, -4]}
    (tmp_path / "trace_validation.jsonl").write_text(json.dumps(row))
    read, written, pre = writing_profile({"run": tmp_path, "split": "validation", "n_flip": 1,
                                          "late_layers": [1], "H1": {"late_share": .75},
                                          "readable_before_late": {"lens": .5}})
    assert pre == 0
    np.testing.assert_allclose(read, [50, 100])
    np.testing.assert_allclose(written, [25, 100])


def test_cost_is_a_ratio_of_counts_and_includes_quarter_strength():
    r = {"model": "example", "H5": {key: {"flip_gained": 36, "control_lost": 38, "net": -2}
                                     for key in EDIT_KEYS}}
    assert {"prior_0.25", "layer_contrast_0.25"} <= set(EDIT_KEYS)
    np.testing.assert_allclose(recoveries(r), [100 * 36 / 38] * 7)


def test_token_ids_are_not_candidate_indices(tmp_path):
    row = {"candidates": [{"answer_token_ids": [v]} for v in (81, 77, 15, 88)]}
    (tmp_path / "pools_validation.jsonl").write_text(json.dumps(row))
    z = {"test_meta": np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 1]]),
         "axes_meta": np.array([[0, 88, 81, 15]])}
    indices = matched_indices(z, {"run": tmp_path, "split": "validation", "n_flip": 1, "n_control": 0})
    np.testing.assert_array_equal(indices, [[3, 2]])


def test_plane_is_shared_orthogonal_and_standardized():
    states = np.random.default_rng(17).normal(size=(24, 2, 6))
    labels = np.arange(len(states)) % 2
    origin, basis = training_plane(states, labels)
    xy = (states - origin) @ basis
    np.testing.assert_allclose(xy.mean((0, 1)), 0, atol=1e-12)
    np.testing.assert_allclose(xy.std((0, 1)), 1)
    assert abs(basis[:, 0] @ basis[:, 1]) < 1e-12
    assert xy[labels == 1, :, 0].mean() > xy[labels == 0, :, 0].mean()


def test_renderer_rejects_colliding_labels(tmp_path):
    plate = Plate(100)
    for label in ["First token", "Last token"]:
        plate.text(40, 25, label)
    with pytest.raises(ValueError, match="Text overlap"):
        plate.save(tmp_path / "overlap.pdf")


def test_overview_is_vector_with_selectable_labels(tmp_path):
    import fitz
    from trace_qa.flip_figures import render_figures
    from trace_qa.flip_overview import EXAMPLE, TOKENS

    path = tmp_path / "flip_overview.pdf"

    candidates = [{"answer_token_ids": ids, "em": int(role == "correct"), "text": "".join(parts),
                   "sources": [{"kind": "greedy" if role == "winner" else "char36"}]}
                  for role, (parts, ids) in TOKENS.items()]
    pool = {"question_id": EXAMPLE, "question": "Chang Beer originates from which country?",
            "candidates": candidates}
    # A minority of large positive margins wins the band mean. Outside the
    # band the signs reverse, so either counting blocks or using all 36 fails.
    trace = {"question_id": EXAMPLE, "group": "flip",
             "lens_cw": [-2] * 14 + [4] * 4 + [-1] * 7 + [-2] * 11,
             "lens_wf": [-3] * 14 + [3] * 11 + [-3] * 11,
             **{role: ids[0] for role, (_, ids) in TOKENS.items()}}
    for filename, row in [("pools", pool), ("trace", trace)]:
        (tmp_path / f"{filename}_confirmation.jsonl").write_text(json.dumps(row))
    r = {"model": "Qwen3-8B", "run": tmp_path, "mid_layers": list(range(14, 25))}
    render_figures([r], [], {}, tmp_path)
    assert not (tmp_path / "flip_leads.pdf").exists()
    assert path.with_suffix(".tex").is_file()
    with fitz.open(path) as pdf:
        page = pdf[0]
        assert not page.get_images()
        assert len(page.get_drawings()) >= 10
        text = page.get_text()
        assert "Suppression" not in text and "Weak retrieval" not in text
        assert "PopQA" not in text and "Excess (pp)" not in text
        assert "di=+1" in "".join(text.split())
        assert all("NimbusRomNo9L" in font[3] or font[3].split("+")[-1].startswith("CM")
                   for font in page.get_fonts())
        for name in ("Qwen3-8B", "Last prompt position", "Attention", "MLP", "Fitted lens", "China",
                     "Viet", "Th", "Middle layers", "Correct only", "Foil only", "Both lead", "Neither leads"):
            assert name in text


def test_excess_bars_keep_sign_and_exclude_failed_controls():
    from trace_qa.flip_figures import _excess_rows

    def result(name, value, p):
        return {"model": name, "H6": {"excess": value}, "holm": {"H2": p}}

    rows = _excess_rows([result("A", .03, .001), result("B", .15, .05)], [result("C", -.04, .01)])
    assert rows == [("TriviaQA", "A", 3.), ("PopQA", "C", -4.)]


def test_depth_bars_display_unweighted_model_means():
    from trace_qa.flip_figures import _depth_means

    rates = np.array([[[40, 70], [50, 80]], [[60, 90], [54, 90]]])
    np.testing.assert_allclose(_depth_means(rates), [[50, 80], [52, 85]])
    with pytest.raises(ValueError):
        _depth_means(rates * 2)


def test_map_preserves_all_four_lead_outcomes_and_uses_band_mean(tmp_path):
    from trace_qa.flip_figures import _lead_map, lead_curves

    rows = [{"group": "flip", "lens_cw": c, "lens_wf": wf} for c, wf in [
        ([2, -1], [1, 1]), ([2, 2], [-1, -1]), ([-1, -1], [1, 1]), ([-1, -1], [-2, -2])]]
    (tmp_path / "trace_validation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    result = {"run": tmp_path, "split": "validation", "n_flip": 4, "mid_layers": [0, 1],
              "H6": {"excess": 0., "p_correct_ahead": .5, "p_foil_ahead": .5}}
    grid, shares = _lead_map(result)
    curves, mid = lead_curves(result)
    np.testing.assert_allclose(curves, [[50, 25], [50, 50]])
    np.testing.assert_allclose(mid, [50, 50])
    np.testing.assert_array_equal(grid, [[1, 0], [3, 3], [0, 0], [2, 2]])
    np.testing.assert_allclose(shares, [25] * 4)


def test_pooled_cost_uses_total_losses():
    from trace_qa.flip_figures import pooled_edits

    def row(gain, loss):
        return {"model": "example", "H5": {k: {"flip_gained": gain, "control_lost": loss,
                                                "net": gain-loss} for k in EDIT_KEYS}}

    np.testing.assert_allclose(pooled_edits([row(1, 2), row(1, 8)]), [[2, 10, 20]] * len(EDIT_KEYS))


def test_bands_follow_midband_outcome_and_keep_every_flip(tmp_path):
    from trace_qa.flip_leads import lead_bands

    rows = [{"group": "flip", "lens_cw": c, "lens_wf": wf} for c, wf in [
        ([-1, -1], [2, 2]), ([2, -1], [1, 1]), ([2, 2], [1, 1]), ([2, 2], [-1, -1]), ([-1, -1], [-2, -2])]]
    (tmp_path / "trace_validation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    bands = lead_bands({"run": tmp_path, "split": "validation", "n_flip": 5, "mid_layers": [0, 1]})
    assert [code for code, _ in bands] == [1, 3, 2, 0]
    # Within the correct-only band, the question leading at more blocks comes first.
    np.testing.assert_array_equal(bands[0][1], [[1, 1], [1, 0]])
    assert [len(grid) for _, grid in bands] == [2, 1, 1, 1]


def test_paired_panels_and_ridges_share_one_gap():
    from trace_qa.flip_figures import gap_densities, paired_coordinates, paired_gaps

    xy = np.zeros((3, 2, 2, 2))
    xy[:, 0, :, 0] = [[1, 4], [0, 2], [-1, 3]]
    xy[:, 1, :, 0] = [[0, 1], [2, 1], [-2, 0]]
    foil, correct = paired_coordinates(xy, 1)
    gaps = paired_gaps([xy])
    np.testing.assert_array_equal(correct - foil, gaps[0][:, 1])
    np.testing.assert_array_equal(gaps[0][:, 0], [1, -2, 1])
    grid = np.linspace(-8, 10, 721)
    density = gap_densities([gaps, [g + 1 for g in gaps]], grid)
    assert density.shape == (1, 2, len(grid))
    np.testing.assert_allclose(density.sum(-1) * (grid[1] - grid[0]), 1, atol=1e-3)
