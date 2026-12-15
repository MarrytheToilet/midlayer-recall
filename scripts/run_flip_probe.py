"""Supplementary probes S1/S2 (configs/flip_supp_protocol_20261203.json).

S1  post-hoc correctness probe faithful to Orgad et al. (LLMsKnow): MLP output at the first/last
    answer token of prompt+candidate, sklearn LogisticRegression defaults, no scaling.
S2  decision-point scorer: last-prompt-token residual (final RMSNorm) h and first-token unembedding
    u_t; S2-lin = scaled LR on h*u_t, S2-mlp = MLP on [h*u_t, h, u_t].
Train on label-free probe_train pools, choose layer/token on a held-out question split, evaluate on
the parent confirmatory pools (validation+confirmation).
"""

import argparse
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from trace_qa.flip import Model, select_item

# LLMsKnow uses LogisticRegression defaults, which may stop at max_iter on unscaled features.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def read(path):
    return [json.loads(line) for line in open(path)]


def usable(record):
    return [i for i, c in enumerate(record["candidates"]) if c["answer_token_ids"] and c["scorable"]]


class Extractor:
    def __init__(self, model, layers):
        self.model, self.layers = model, layers
        self.mlp, self.block = {}, {}
        self.hooks = []
        for l in layers:
            layer = model.layers[l]
            self.hooks.append(layer.mlp.register_forward_hook(
                lambda m, a, o, l=l: self.mlp.__setitem__(l, o.float())))
            self.hooks.append(layer.register_forward_hook(
                lambda m, a, o, l=l: self.block.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float())))
        self.norm = model.model.model.norm

    @torch.inference_mode()
    def candidates(self, prompt, answers):
        """S1 features [n, 2(first,last), layers, d] for prompt+answer, right padded."""
        dev = self.model.device
        n, P = len(answers), len(prompt)
        T = P + max(len(a) for a in answers)
        ids = torch.zeros(n, T, dtype=torch.long, device=dev)
        mask = torch.zeros(n, T, dtype=torch.long, device=dev)
        for i, a in enumerate(answers):
            ids[i, :P + len(a)] = torch.tensor(prompt + a, device=dev)
            mask[i, :P + len(a)] = 1
        self.model.model(input_ids=ids, attention_mask=mask)
        rows = torch.arange(n, device=dev)
        first = torch.full((n,), P, device=dev)
        last = torch.tensor([P + len(a) - 1 for a in answers], device=dev)
        out = torch.stack([torch.stack([self.mlp[l][rows, pos] for l in self.layers], 1)
                           for pos in (first, last)], 1)
        return out.half().cpu().numpy()

    @torch.inference_mode()
    def decision(self, prompt):
        """S2 state [layers, d]: final-RMSNorm-normalised residual after each block at the last prompt token."""
        self.model.model(torch.tensor([prompt], device=self.model.device))
        h = torch.stack([self.block[l][0, -1] for l in self.layers])
        return self.norm(h.to(self.norm.weight.dtype)).float().half().cpu().numpy()

    def close(self):
        for h in self.hooks:
            h.remove()


def token_units(record, idx):
    """Distinct first tokens among usable candidates -> (token, label, best-ll candidate index)."""
    units = {}
    for i in idx:
        c = record["candidates"][i]
        t = c["answer_token_ids"][0]
        u = units.setdefault(t, {"label": 0, "best": i})
        u["label"] |= int(bool(c["em"]))
        if c["ll_mean"] > record["candidates"][u["best"]]["ll_mean"]:
            u["best"] = i
    return units


def extract(ext, records, cap=None):
    s1, s1_meta, s2, s2_units = [], [], [], []
    start = time.time()
    for qi, r in enumerate(records):
        idx = usable(r)
        if cap is not None and idx:
            idx = ([0] if 0 in idx else []) + sorted([i for i in idx if i != 0],
                                                     key=lambda i: -r["candidates"][i]["ll_mean"])[:cap - (0 in idx)]
        if idx:
            s1.append(ext.candidates(r["prompt_token_ids"], [r["candidates"][i]["answer_token_ids"] for i in idx]))
            s1_meta += [(qi, i, int(bool(r["candidates"][i]["em"]))) for i in idx]
        s2.append(ext.decision(r["prompt_token_ids"]))
        s2_units += [(qi, t, u["label"], u["best"]) for t, u in token_units(r, idx).items()]
        if qi % 200 == 0:
            print(f"extract {qi}/{len(records)} {time.time() - start:.0f}s", flush=True)
    return (np.concatenate(s1), np.array(s1_meta)), (np.stack(s2), np.array(s2_units))


def auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


class MLP(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(3 * d, 512), torch.nn.GELU(), torch.nn.Linear(512, 1))

    def forward(self, h, u):
        return self.net(torch.cat([h * u, h, u], -1)).squeeze(-1)


def train_mlp(H, units, sel_mask, W, seed, dev):
    torch.manual_seed(seed)
    q, t, y = (torch.tensor(units[:, k], device=dev) for k in range(3))
    H = torch.tensor(H, device=dev, dtype=torch.float32)
    tr, va = torch.tensor(~sel_mask, device=dev), torch.tensor(sel_mask, device=dev)
    net = MLP(H.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def scores(mask):
        out = []
        with torch.no_grad():
            for b in torch.split(mask.nonzero()[:, 0], 4096):
                out.append(net(H[q[b]], W[t[b]]))
        return torch.cat(out).cpu().numpy()

    best, state, bad = -1, None, 0
    tr_idx = tr.nonzero()[:, 0]
    for epoch in range(30):
        net.train()
        for b in torch.split(tr_idx[torch.randperm(len(tr_idx), generator=gen).to(dev)], 512):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(H[q[b]], W[t[b]]), y[b].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        a = auc(units[sel_mask, 2], scores(va))
        if a > best:
            best, state, bad = a, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 3:
                break
    net.load_state_dict(state)
    net.eval()

    def score(Hx, ux):
        Hx = torch.tensor(Hx, device=dev, dtype=torch.float32)
        with torch.no_grad():
            return torch.cat([net(Hx[qq], W[tt]) for qq, tt in zip(
                torch.split(torch.tensor(ux[:, 0], device=dev), 4096),
                torch.split(torch.tensor(ux[:, 1], device=dev), 4096))]).cpu().numpy()
    return best, score


def evaluate(records, cand_scores, token_scores, samples, seed):
    """M1-M3 for one scorer. cand_scores: {(q, i): s}; token_scores: {(q, t): s}."""
    n_q = len(records)
    sel_em, items = [], []
    for qi, r in enumerate(records):
        idx = usable(r)
        if cand_scores is not None:
            pick = max(idx, key=lambda i: cand_scores[(qi, i)]) if idx else 0
        else:
            units = token_units(r, idx)
            pick = units[max(units, key=lambda t: token_scores[(qi, t)])]["best"] if units else 0
        sel_em.append(int(bool(r["candidates"][pick]["em"])))
        item, _ = select_item(r)
        if item is None:
            continue
        if cand_scores is not None:
            tok = {}
            for i in idx:
                t = r["candidates"][i]["answer_token_ids"][0]
                tok[t] = max(tok.get(t, -np.inf), cand_scores[(qi, i)])
        else:
            tok = {t: token_scores[(qi, t)] for t in token_units(r, idx)}
        s = {k: tok.get(item[k], -np.inf) for k in ("correct", "winner", "foil")}
        items.append({"q": qi, "group": item["group"], "sel_em": sel_em[-1],
                      "c_ahead": int(s["correct"] > s["winner"]), "f_ahead": int(s["foil"] > s["winner"])})
    flips = [x for x in items if x["group"] == "flip"]
    controls = [x for x in items if x["group"] == "control"]
    d = np.array([x["c_ahead"] - x["f_ahead"] for x in flips], dtype=float)
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (samples, len(d)))].mean(1) if len(d) else np.zeros(1)
    greedy = np.mean([int(bool(r["candidates"][0]["em"])) for r in records])
    return {"n_questions": n_q, "accuracy": float(np.mean(sel_em)), "greedy_accuracy": float(greedy),
            "flip_gained": sum(x["sel_em"] for x in flips), "control_lost": sum(1 - x["sel_em"] for x in controls),
            "net": sum(x["sel_em"] for x in flips) - sum(1 - x["sel_em"] for x in controls),
            "n_flip": len(flips), "n_control": len(controls),
            "p_correct_ahead": float(np.mean([x["c_ahead"] for x in flips])) if flips else float("nan"),
            "p_foil_ahead": float(np.mean([x["f_ahead"] for x in flips])) if flips else float("nan"),
            "excess": float(d.mean()) if len(d) else float("nan"),
            "excess_ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))],
            "excess_upper95": float(np.quantile(boot, .95)),
            "paired": {x["q"]: x["c_ahead"] - x["f_ahead"] for x in flips}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/flip_supp_protocol_20261203.json")
    parser.add_argument("--parent", default="configs/flip_protocol_20261203.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--train", required=True, help="dir with pools_probe_train.jsonl; results written here")
    parser.add_argument("--test", required=True, help="parent run dir with confirmatory pools")
    parser.add_argument("--max-train", type=int)
    args = parser.parse_args()
    protocol = json.load(open(args.protocol))
    parent = json.load(open(args.parent))
    P, seed = protocol["probe"], protocol["seed"]
    samples = parent["hypotheses"]["bootstrap"]["samples"]
    out = Path(args.train)
    model = Model(args.model, torch.float32)
    K = model.n_layers
    layers = sorted({max(0, round(f * K) - 1) for f in P["layer_depths"]})
    train = read(out / "pools_probe_train.jsonl")[:args.max_train]
    test = [r for s in parent["confirmatory_splits"] for r in read(Path(args.test) / f"pools_{s}.jsonl")]
    ext = Extractor(model, layers)
    (Xtr, mtr), (Htr, utr) = extract(ext, train, P["train_candidates_per_question"])
    (Xte, mte), (Hte, ute) = extract(ext, test)
    ext.close()
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    sel_q = np.zeros(len(train), bool)
    sel_q[order[:len(train) // 5]] = True
    s1_sel, s2_sel = sel_q[mtr[:, 0]], sel_q[utr[:, 0]]
    results = {"model": Path(args.model).name, "layers": layers, "n_train_questions": len(train),
               "n_test_questions": len(test), "train_candidates": len(mtr), "train_tokens": len(utr),
               "train_positive_rate": float(mtr[:, 2].mean()), "selection": {}}
    # S1: LLMsKnow-faithful probe.
    best = None
    for ti, token in enumerate(("first", "last")):
        for li, l in enumerate(layers):
            X = Xtr[:, ti, li].astype(np.float32)
            clf = LogisticRegression(random_state=seed).fit(X[~s1_sel], mtr[~s1_sel, 2])
            a = auc(mtr[s1_sel, 2], clf.predict_proba(X[s1_sel])[:, 1])
            results["selection"][f"S1_{token}_L{l}"] = a
            print(f"S1 {token} L{l} sel AUC {a:.3f}", flush=True)
            if best is None or a > best[0]:
                best = (a, ti, li, clf)
    _, ti, li, clf = best
    s1 = clf.predict_proba(Xte[:, ti, li].astype(np.float32))[:, 1]
    results["S1"] = {"token": ("first", "last")[ti], "layer": layers[li], "selection_auc": best[0],
                     "test_auc": auc(mte[:, 2], s1)}
    results["S1"].update(evaluate(test, {(int(q), int(i)): float(s) for (q, i, _), s in zip(mte, s1)},
                                  None, samples, seed))
    del Xtr, Xte
    # S2-lin: scaled LR on h*u_t at the decision point.
    W = model.model.lm_head.weight.detach().float()
    Wn = W.cpu().numpy()

    def prod(H, units, li):
        return H[units[:, 0], li].astype(np.float32) * Wn[units[:, 1]]
    best = None
    for li, l in enumerate(layers):
        Xa, Xb = prod(Htr, utr[~s2_sel], li), prod(Htr, utr[s2_sel], li)
        scaler = StandardScaler().fit(Xa)
        clf = LogisticRegression(random_state=seed).fit(scaler.transform(Xa), utr[~s2_sel, 2])
        a = auc(utr[s2_sel, 2], clf.predict_proba(scaler.transform(Xb))[:, 1])
        results["selection"][f"S2lin_L{l}"] = a
        print(f"S2-lin L{l} sel AUC {a:.3f}", flush=True)
        if best is None or a > best[0]:
            best = (a, li, scaler, clf)
    a, li, scaler, clf = best
    s2 = clf.predict_proba(scaler.transform(prod(Hte, ute, li)))[:, 1]
    results["S2_lin"] = {"layer": layers[li], "selection_auc": a, "test_auc": auc(ute[:, 2], s2)}
    results["S2_lin"].update(evaluate(test, None, {(int(q), int(t)): float(s) for (q, t, _, _), s in zip(ute, s2)},
                                      samples, seed))
    # S2-mlp.
    best = None
    for li, l in enumerate(layers):
        a, score = train_mlp(Htr[:, li], utr, s2_sel, W, seed, model.device)
        results["selection"][f"S2mlp_L{l}"] = a
        print(f"S2-mlp L{l} sel AUC {a:.3f}", flush=True)
        if best is None or a > best[0]:
            best = (a, li, score)
    a, li, score = best
    s2m = score(Hte[:, li], ute)
    results["S2_mlp"] = {"layer": layers[li], "selection_auc": a, "test_auc": auc(ute[:, 2], s2m)}
    results["S2_mlp"].update(evaluate(test, None, {(int(q), int(t)): float(s) for (q, t, _, _), s in zip(ute, s2m)},
                                      samples, seed))
    # Final-logit baseline (what greedy uses) for M1.
    logit = np.einsum("nd,nd->n", Hte[ute[:, 0], -1].astype(np.float32), Wn[ute[:, 1]])
    results["final_logit_token_auc"] = auc(ute[:, 2], logit)
    # S1 vs S2-mlp: paired difference of excess indicators over flip items.
    a, b = results["S1"]["paired"], results["S2_mlp"]["paired"]
    keys = sorted(set(a) & set(b))
    diff = np.array([a[k] - b[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), (samples, len(diff)))].mean(1) if len(diff) else np.zeros(1)
    results["S1_minus_S2mlp_excess"] = {"mean": float(diff.mean()) if len(diff) else float("nan"),
                                        "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))],
                                        "p_one_sided": float((boot <= 0).mean())}
    for k in ("S1", "S2_lin", "S2_mlp"):
        results[k]["paired"] = {str(q): v for q, v in results[k]["paired"].items()}
    json.dump(results, open(out / "probe_results.json", "w"), indent=1)
    np.savez_compressed(out / "probe_test_scores.npz", s1_meta=mte, s1=s1, s2_units=ute, s2_lin=s2, s2_mlp=s2m)
    for k in ("S1", "S2_lin", "S2_mlp"):
        r = results[k]
        print(f"{k}: test AUC {r['test_auc']:.3f} acc {r['accuracy']:.3f} (greedy {r['greedy_accuracy']:.3f}) "
              f"net {r['net']:+d} | c-ahead {r['p_correct_ahead']:.2f} f-ahead {r['p_foil_ahead']:.2f} "
              f"excess {r['excess']:+.2f} CI90 {np.round(r['excess_ci90'], 2)}", flush=True)
    print(f"final logit token AUC {results['final_logit_token_auc']:.3f}; S1-S2mlp {results['S1_minus_S2mlp_excess']}")


if __name__ == "__main__":
    main()
