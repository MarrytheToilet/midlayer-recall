"""Regression tests for the first-token paper's table definitions."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_evidence_popqa import premise_row
from scripts.flip_tables import score_contest
from scripts.report_flip import edit_detail_table, pool_stats, repair_table


def test_premise_columns_keep_condition_and_denominator_together():
    row = {"settings": {
        "premise_true": {"gained": 3, "lost": 1, "n_flip": 4, "n_control": 10},
        "premise_other": {"gained": 1, "lost": 6, "n_flip": 4, "n_control": 10},
    }}
    values = premise_row("model", row).removesuffix(r" \\").split(" & ")
    assert values == ["model", "PopQA", "4", "10", "75.0", "10.0", "25.0", "60.0"]
    row["settings"]["premise_other"]["n_control"] = 9
    with pytest.raises(ValueError, match="denominators differ"):
        premise_row("model", row)


def test_replacement_length_and_net_counts(tmp_path):
    rows = []
    for old, new, correct in [(3, 1, 1), (1, 1, 1), (1, 4, 0), (2, 3, 1)]:
        candidates = [{"answer_token_ids": [1] * old, "em": 1 - correct},
                      {"answer_token_ids": [2] * new, "em": correct}]
        picks = {"greedy": 0, "ll_sum": 1, "ll_mean": int(new > old)}
        selection = {key: {"index": i, "em": candidates[i]["em"]} for key, i in picks.items()}
        rows.append({"candidates": candidates, "evaluation": {"selection": selection, "covered": True}})
    (tmp_path / "pools_validation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    changes = {}
    stats = pool_stats(tmp_path, "validation", changes)
    assert changes["ll_sum"] == {"gains": 3, "losses": 1, "net": 2, "by_length": [1, 1, 0]}
    assert changes["ll_mean"]["by_length"] == [0, 0, 0]
    name = "Qwen3-4B"
    repair_table([{"model": name}], {name: stats}, {}, {name: changes}, tmp_path / "repair.tex")
    length = (tmp_path / "flip_length.tex").read_text()
    assert "Qwen3-4B & 1 & 1 & 0 & 0 & 0 & 0" in length
    assert "All & 1 & 1 & 0 & 0 & 0 & 0" in length
    assert " & 3 & 1 & +2 & " in (tmp_path / "repair.tex").read_text()
    for table in tmp_path.glob("*.tex"):
        lines = table.read_text().splitlines()
        assert lines[0].startswith(r"\begin{tabular*}{\linewidth}")
        assert lines[-1] == r"\end{tabular*}"


def test_manuscript_tables_use_available_width_without_scaling():
    paper = Path(__file__).resolve().parents[1] / "paper/acl"
    for folder in ("tables", "generated", "sections"):
        for source in (paper / folder).glob("*.tex"):
            for line in source.read_text().splitlines():
                if r"\begin{tabular" in line:
                    assert line.startswith(r"\begin{tabular*}{\linewidth}"), source
                assert r"\resizebox" not in line, source


def test_probe_contest_uses_best_correct_and_separates_pair_from_pool():
    labels = np.array([False, True, False, True])
    scores = np.array([.4, .3, .9, .7])
    assert score_contest(scores, labels, 0) == (1, 0)
    assert score_contest(scores, labels, 2) == (0, 0)
    scores[2] = .6
    assert score_contest(scores, labels, 0) == (1, 1)
    with pytest.raises(ValueError, match="incorrect rival"):
        score_contest(scores, labels, 1)
    scores[2] = .7
    with pytest.raises(ValueError, match="tied"):
        score_contest(scores, labels, 0)


def test_model_edit_counts_and_totals(tmp_path):
    from trace_qa.flip_figures import EDIT_KEYS

    def row(name, gain, loss):
        counts = {"flip_gained": gain, "control_lost": loss, "net": gain - loss}
        return {"model": name, "H5": {k: counts.copy() for k in EDIT_KEYS}}

    models = [row("Qwen3-4B", 4, 5), row("Qwen3-8B", 5, 7)]
    dest = tmp_path / "edits.tex"
    edit_detail_table(models, dest)
    assert dest.read_text().count("4 & 5 & $-$1 & 5 & 7 & $-$2 & 9 & 12 & $-$3") == len(EDIT_KEYS)
    models[1]["H5"]["prior_0.25"]["net"] = 2
    with pytest.raises(ValueError, match="Inconsistent edit counts"):
        edit_detail_table(models, dest)
