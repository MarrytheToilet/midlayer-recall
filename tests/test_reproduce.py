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
