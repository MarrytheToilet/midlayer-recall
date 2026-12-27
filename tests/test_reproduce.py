"""Small, offline tests of the public reproduction commands."""

from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pytest

from scripts import reproduce
from scripts.plot_readme import selector_row


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Score verification must work offline")

    monkeypatch.setattr(socket, "create_connection", fail)


def test_published_archive_is_in_the_checkout():
    path = reproduce.ROOT / "scores" / reproduce.ARCHIVE
    assert reproduce.fetch_scores(None) == path


def test_quick_rejects_unverified_input(tmp_path):
    archive = tmp_path / "scores.zip"
    archive.write_bytes(b"partial download")
    with pytest.raises(ValueError, match="SHA-256"):
        reproduce.fetch_scores(archive)


def test_lookup_order_and_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    monkeypatch.setattr(
        reproduce, "DIGEST", reproduce.hashlib.sha256(b"scores").hexdigest()
    )
    cached = tmp_path / "outputs" / reproduce.ARCHIVE
    bundled = tmp_path / "scores" / reproduce.ARCHIVE
    explicit = tmp_path / "copy.zip"
    with pytest.raises(FileNotFoundError, match="--archive"):
        reproduce.fetch_scores(None)
    cached.parent.mkdir()
    cached.write_bytes(b"scores")
    assert reproduce.fetch_scores(None) == cached
    bundled.parent.mkdir()
    bundled.write_bytes(b"scores")
    assert reproduce.fetch_scores(None) == bundled
    bundled.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        reproduce.fetch_scores(None)
    explicit.write_bytes(b"scores")
    assert reproduce.fetch_scores(explicit) == explicit


def test_selector_table_uses_tie_aware_auc_and_counts_correct_defaults(tmp_path):
    # One covered error and one control. Tied positive/negative scores across
    # questions receive half credit. Padding must not affect AUC.
    for split, labels, probe, likelihood in [
        ("validation", [0, 1, 0], [0.3, 0.8, -np.inf], [-1, -2, -np.inf]),
        ("confirmation", [1, 0, 0], [0.3, 0.6, -np.inf], [-1, -2, -np.inf]),
    ]:
        np.savez(
            tmp_path / f"TriviaQA_tiny_{split}.npz",
            em=[labels],
            probe=[probe],
            ll=[likelihood],
        )
    assert selector_row(tmp_path, "tiny") == {
        "model": "tiny",
        "auc": "0.625",
        "probe_gain": 1,
        "probe_loss": 1,
        "probe_net": 0,
        "sum_gain": 0,
        "sum_loss": 0,
        "sum_net": 0,
    }


def test_full_plan_covers_five_models_and_freezes_before_evaluation(tmp_path):
    path = Path(reproduce.__file__)
    plan = subprocess.check_output(
        [sys.executable, str(path), "full", "--dry-run"], cwd=tmp_path, text=True
    )
    assert plan.count("run_flip.py --protocol") == 15
    assert plan.count("run_flip_probe.py") == plan.count("run_flip_dola.py") == 5
    assert plan.index("run_d0.py") < plan.index("run_flip.py")
    assert plan.index("audit_flip_switch.py tune") < plan.index(
        "audit_flip_switch.py evaluate"
    )
    assert "build_flip_supplement.py --numerics-only" in plan
    assert not list(tmp_path.iterdir())


def test_peak_counts_reproduce_primary_results_without_model_arrays(tmp_path):
    import csv
    from zipfile import ZipFile

    path = reproduce.ROOT / "scores" / reproduce.PEAK_ARCHIVE
    with ZipFile(path) as archive:
        assert sorted(archive.namelist()) == [
            "comparisons.csv",
            "counts.csv",
            "strength.csv",
        ]
    reproduce.check_peaks(path, tmp_path)
    with (tmp_path / "comparisons.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9
    qwen = {r["rule"]: r for r in rows if r["model"] == "Qwen3-8B"}
    assert round(float(qwen["uniform"]["gap"]), 2) == 14.24
    assert round(float(qwen["top_final"]["gap"]), 2) == 0.74
    assert float(qwen["seeded"]["lost_count"]) == 72
    assert float(qwen["seeded"]["gained_count"]) == 15


def test_peaks_rejects_unverified_input_before_writing(tmp_path):
    archive = tmp_path / "scores.zip"
    archive.write_bytes(b"partial download")
    with pytest.raises(ValueError, match="SHA-256"):
        reproduce.check_peaks(archive, tmp_path / "tables")
    assert not (tmp_path / "tables").exists()


def test_peak_tables_tolerate_rounding_but_reject_changed_or_missing_rows(tmp_path):
    ref, actual = tmp_path / "ref.csv", tmp_path / "actual.csv"
    ref.write_text("model,gap\nexample,1.23\n")
    actual.write_text("model,gap\nexample,1.230001\n")
    reproduce.compare_tables(ref, actual)
    for rows in ["", "other,1.23\n", "example,1.25\n", "example,1.23\nextra,3\n"]:
        actual.write_text("model,gap\n" + rows)
        with pytest.raises(ValueError, match="differs"):
            reproduce.compare_tables(ref, actual)


def test_peak_plan_checks_each_model_before_scoring_and_reuses_primary_results(
    tmp_path,
):
    plan = subprocess.check_output(
        [
            sys.executable,
            reproduce.__file__,
            "peaks",
            "--models-dir",
            "models",
            "--out",
            "results",
            "--dry-run",
        ],
        cwd=tmp_path,
        text=True,
    )
    assert (
        plan.count("check_decoy_d0.py") == plan.count("fit_popqa_decoy_probe.py") == 3
    )
    for model in ("Qwen3-4B", "Qwen3-8B", "Llama-3.1-8B-Instruct"):
        checkpoint = tmp_path / "models" / model
        assert (
            plan.index(f"check_decoy_d0.py {checkpoint}")
            < plan.index(f"run_popqa_decoys.py generate {checkpoint}")
            < plan.index(f"run_popqa_decoys.py reference {checkpoint}")
            < plan.index(f"run_popqa_decoys.py chat {checkpoint}")
            < plan.index("analyze_popqa_decoys.py")
            < plan.index(f"fit_popqa_decoy_probe.py {checkpoint}")
            < plan.index("analyze_popqa_followup.py")
        )
    assert not list(tmp_path.iterdir())


def test_peak_model_run_preserves_existing_results(tmp_path):
    previous = tmp_path / "comparisons.csv"
    previous.write_text("unchanged")
    with pytest.raises(ValueError, match="empty"):
        reproduce.run_peak_models(tmp_path / "models", tmp_path, False)
    assert previous.read_text() == "unchanged"
