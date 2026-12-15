import numpy as np
import pytest

from trace_qa.write_subspaces import difference_basis, donor_units, training_indices, weight_metric_basis, write_decomposition


def test_difference_basis_matches_svd_and_is_pair_orientation_invariant():
    rng = np.random.default_rng(913)
    values = rng.normal(size=(8, 20))
    basis = difference_basis(values, 3)
    _, _, vh = np.linalg.svd(values, full_matrices=False)
    assert np.allclose(basis.T @ basis, np.eye(3))
    assert np.allclose(basis @ basis.T, vh[:3].T @ vh[:3])
    values[[1, 4, 7]] *= -1
    changed = difference_basis(values, 3)
    assert np.allclose(changed @ changed.T, basis @ basis.T)
    with pytest.raises(ValueError, match="independent"):
        difference_basis(np.ones((8, 20)), 3)


def test_training_excludes_same_cue_and_overlapping_subjects():
    target = {"cue_token_id": 7, "subject_ids": ["a", "b"]}
    pairs = [target, {"cue_token_id": 7, "subject_ids": ["c", "d"]},
             {"cue_token_id": 8, "subject_ids": ["b", "e"]},
             {"cue_token_id": 9, "subject_ids": ["f", "g"]}]
    assert training_indices(target, pairs) == [3]


def test_signed_unit_selection_is_symmetric_and_preserves_opposing_contributions():
    down = np.array([[1., -2., 3., 4.], [2., 1., -1., -2.]])
    difference = np.array([2., 3., -1., 4.])
    head = np.array([1., -1.])
    chosen, signed = donor_units(difference, down, head, 2)
    reverse, other_signed = donor_units(-difference, down, -head, 2)
    assert set(chosen) == {1, 2}
    assert np.array_equal(chosen, reverse) and np.array_equal(signed, other_signed)
    assert np.sum(signed[chosen]) > np.sum(signed)
    assert signed.sum() == pytest.approx(-head @ (down @ difference))


def test_direction_and_scale_reconstruct_actual_margin_change():
    h = np.array([3., -1., 2.])
    delta = np.array([-.5, 1., .2])
    head = np.array([2., -3., 1.])
    result = write_decomposition(h, delta, head, 1e-6)
    before = h @ head / np.sqrt(np.mean(h*h) + 1e-6)
    after = (h+delta) @ head / np.sqrt(np.mean((h+delta)**2) + 1e-6)
    assert result["total_shift"] == pytest.approx(before-after)


def test_weight_metric_basis_projects_the_actual_output_space():
    rng = np.random.default_rng(2031)
    values = rng.normal(size=(12, 32))
    down = rng.normal(size=(16, 32))
    lift, output_basis = weight_metric_basis(values, down, 4)
    assert np.allclose(output_basis.T @ output_basis, np.eye(4))
    assert np.allclose(down @ lift, output_basis)
    _, _, vh = np.linalg.svd(values @ down.T, full_matrices=False)
    assert np.allclose(output_basis @ output_basis.T, vh[:4].T @ vh[:4])
    heldout = rng.normal(size=32)
    actual = down @ (lift @ (output_basis.T @ (down @ heldout)))
    expected = output_basis @ (output_basis.T @ (down @ heldout))
    assert np.allclose(actual, expected)
    values[[2, 5, 8]] *= -1
    _, changed = weight_metric_basis(values, down, 4)
    assert np.allclose(changed @ changed.T, output_basis @ output_basis.T)


def test_contrast_constructor_uses_question_difference_without_target_metadata():
    import importlib.util
    from pathlib import Path
    import torch
    path = Path(__file__).resolve().parents[1] / "scripts/run_hidden_subspaces.py"
    spec = importlib.util.spec_from_file_location("contrast_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(331)
    down = torch.nn.Linear(32, 16, bias=False)
    difference = torch.randn(32)
    with torch.inference_mode():
        output = dict(module.vectors(difference, down, {"pair_id": "test"}, {},
                                     {"mode": "contrast", "random_replicates": 3, "seed": 20261031}))
        assert len(output) == 5 and not output["natural"].any()
        assert torch.equal(output["reverse_full"], -difference)
        for name, vector in output.items():
            if name.startswith("random_reverse"):
                assert down(vector).norm() == pytest.approx(float(down(difference).norm()), abs=1e-6)
