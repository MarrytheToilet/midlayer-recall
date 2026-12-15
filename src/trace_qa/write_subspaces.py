"""Cross-question feature geometry and signed writes through a frozen MLP."""

import numpy as np


def difference_basis(differences, rank):
    """Uncentered SVD span: pair orientation changes must not change the space."""
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 2 or not 0 < rank <= min(values.shape):
        raise ValueError("The requested rank must fit the difference matrix")
    gram = values @ values.T
    eigenvalues, vectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1][:rank]
    if eigenvalues[order[-1]] <= max(eigenvalues[order[0]] * 1e-12, 1e-20):
        raise ValueError("Not enough independent training differences")
    basis = values.T @ vectors[:, order] / np.sqrt(eigenvalues[order])[None, :]
    return np.linalg.qr(basis, mode="reduced")[0]


def training_indices(target, pairs):
    """Hold out all identical cues and any overlapping entity subjects."""
    subjects = set(target["subject_ids"])
    return [i for i, pair in enumerate(pairs)
            if pair["cue_token_id"] != target["cue_token_id"]
            and not subjects.intersection(pair["subject_ids"])]


def weight_metric_basis(differences, down, rank):
    """Fit an output-write SVD and lift its coordinates through natural features."""
    values = np.asarray(differences, dtype=np.float64)
    outputs = values @ np.asarray(down, dtype=np.float64).T
    eigenvalues, vectors = np.linalg.eigh(outputs @ outputs.T)
    order = np.argsort(eigenvalues)[::-1][:rank]
    if len(order) != rank or eigenvalues[order[-1]] <= max(eigenvalues[order[0]] * 1e-12, 1e-20):
        raise ValueError("Not enough independent output-write differences")
    coordinates = vectors[:, order] / np.sqrt(eigenvalues[order])[None, :]
    output_basis, triangular = np.linalg.qr(outputs.T @ coordinates, mode="reduced")
    feature_lift = np.linalg.solve(triangular.T, (values.T @ coordinates).T).T
    return feature_lift, output_basis


def donor_units(change, down, effective_head, count):
    """Gold-target-assisted diagnostic: retain largest donor-directed unit writes."""
    contribution = -(np.asarray(down).T @ np.asarray(effective_head)) * np.asarray(change)
    order = np.argsort(-contribution, kind="stable")
    return order[contribution[order] > 0][:count], contribution


def write_decomposition(residual, change, effective_head, epsilon):
    """Exact donor shift = directional write + RMS scale contribution (zero bias)."""
    residual = np.asarray(residual, dtype=np.float64)
    change = np.asarray(change, dtype=np.float64)
    effective_head = np.asarray(effective_head, dtype=np.float64)
    old_scale = np.sqrt(np.mean(residual ** 2) + epsilon)
    new_scale = np.sqrt(np.mean((residual + change) ** 2) + epsilon)
    directional = -float(change @ effective_head) / new_scale
    scaling = float((residual @ effective_head) * (1 / old_scale - 1 / new_scale))
    return {"directional_shift": directional, "rms_scale_shift": scaling,
            "total_shift": directional + scaling}
