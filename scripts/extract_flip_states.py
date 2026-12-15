"""Persist the candidate hidden states behind the S1 probe (paper fig:hidden).

`run_flip_probe.py` trains the S1 probe but keeps only its scores. The figure needs the features
themselves, so this script re-runs the same extraction and stores, per candidate, a compact
label-free projection of the MLP-output hidden state:

  * a PCA basis fitted once on probe_train candidates (no labels involved), and
  * every candidate's coordinates in that basis, at both S1 answer tokens and all protocol layers.

Train coordinates are kept too, so a probe can be refit inside the projected space at analysis
time and its decision direction used as the figure's x axis. Labels live only in `*_meta`.

Output: outputs/flip_supp/<model>/hidden_states.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA

from run_flip_probe import Extractor, read, usable
from trace_qa.flip import Model, select_item

DIMS = 32  # retained PCA dimensions: enough for a 2-D plane plus a density panel


def label_free_cap(record, cap):
    """Mirror run_flip_probe.extract's train-candidate rule so PCA sees the same distribution."""
    idx = usable(record)
    if cap is None or not idx:
        return idx
    head = [0] if 0 in idx else []
    rest = sorted([i for i in idx if i != 0], key=lambda i: -record["candidates"][i]["ll_mean"])
    return head + rest[:cap - len(head)]


def features(ext, record, idx):
    return ext.candidates(record["prompt_token_ids"],
                          [record["candidates"][i]["answer_token_ids"] for i in idx])


def project(ext, records, pick, mean, comps, cap=None, progress=""):
    """PCA-project every usable candidate of every record -> (coords, meta, norms)."""
    coords, meta, norms = [], [], []
    for qi, r in enumerate(records):
        idx = pick(r, cap)
        if not idx:
            continue
        f = features(ext, r, idx).astype(np.float32)  # [n, 2, L, d]
        flat = f.reshape(-1, f.shape[-1])
        coords.append(((flat - mean) @ comps.T).reshape(*f.shape[:3], DIMS).astype(np.float16))
        norms.append(np.linalg.norm(flat, axis=-1).reshape(f.shape[:3]).astype(np.float16))
        meta += [(qi, i, int(bool(r["candidates"][i]["em"]))) for i in idx]
        if progress and qi % 200 == 0:
            print(f"{progress} {qi}/{len(records)}", flush=True)
    return np.concatenate(coords), np.array(meta, dtype=np.int32), np.concatenate(norms)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/flip_supp_protocol_20261203.json")
    parser.add_argument("--parent", default="configs/flip_protocol_20261203.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-train", type=int, default=800,
                        help="probe_train questions used to fit the PCA basis")
    args = parser.parse_args()

    protocol, parent = json.load(open(args.protocol)), json.load(open(args.parent))
    P = protocol["probe"]
    model = Model(args.model, torch.float32)
    layers = sorted({max(0, round(f * model.n_layers) - 1) for f in P["layer_depths"]})
    ext = Extractor(model, layers)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = P["train_candidates_per_question"]

    train = read(Path(args.train) / "pools_probe_train.jsonl")[:args.max_train]
    tests = [r for s in parent["confirmatory_splits"] for r in read(Path(args.test) / f"pools_{s}.jsonl")]

    # --- PCA basis over the probe_train candidate distribution (labels never touched) ---
    basis, seen = [], 0
    for r in train:
        idx = label_free_cap(r, cap)
        if not idx:
            continue
        f = features(ext, r, idx)
        basis.append(f.reshape(-1, f.shape[-1]).astype(np.float32))
        seen += len(idx)
        if seen >= 12000:
            break
    pca = PCA(n_components=DIMS, random_state=0).fit(np.concatenate(basis))
    mean, comps = pca.mean_.astype(np.float32), pca.components_.astype(np.float32)
    print(f"PCA basis: {seen} candidates, top-4 var {pca.explained_variance_ratio_[:4].sum():.3f}", flush=True)

    tr_coords, tr_meta, tr_norms = project(ext, train, label_free_cap, mean, comps, cap, "train")
    te_coords, te_meta, te_norms = project(ext, tests, lambda r, c: usable(r), mean, comps, None, "test")

    axes = [(qi, item["correct"], item["winner"], item["foil"])
            for qi, r in enumerate(tests) for item, _ in [select_item(r)] if item is not None]
    ext.close()

    np.savez_compressed(
        out / "hidden_states.npz",
        train_coords=tr_coords, train_meta=tr_meta, train_norms=tr_norms,
        test_coords=te_coords, test_meta=te_meta, test_norms=te_norms,
        layers=np.array(layers, dtype=np.int32),
        pca_mean=mean.astype(np.float16), pca_comp=comps.astype(np.float16),
        explain=pca.explained_variance_ratio_.astype(np.float32),
        axes_meta=np.array(axes, dtype=np.int32),
        model=np.array([Path(args.model).name]),
    )
    print(f"wrote {out / 'hidden_states.npz'}: train {len(tr_meta)} cands, test {len(te_meta)} cands, "
          f"{len(axes)} items, layers {layers}", flush=True)


if __name__ == "__main__":
    main()
