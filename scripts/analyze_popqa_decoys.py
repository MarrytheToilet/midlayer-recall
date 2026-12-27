"""Rescore saved PopQA decoy audits, including exact random-set expectations."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from trace_qa.popqa_decoys import contrast, draw_indices, sha, uniform_pass

COLS = ["relation", "same", "gap", "lost", "gained", "turnover", "relation_repeat", "same_repeat"]
SPEC = ("raw_peak", "raw_mean", "ridge_peak", "ridge_mean")
RULES = ("uniform", "top_final", "top_branch", "allow_winner", "seeded")


def write_csv(path, records):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def probabilities(wins, counts):
    return np.array([uniform_pass(int(wins.sum()), len(wins), k) for k in counts])


def cases(items, data, cfg, meta, compact=None):
    counts = cfg["decoy_counts"]
    results, native, records = [], [], []
    ids = data["ids"]
    flags = np.array([data[key][:, :1] > data[key] for key in SPEC])
    for i, r in enumerate(items):
        if r["group"] != "flip" or not r["content_target"]:
            continue
        tid = r["target"]
        assert ids[i, 0] == tid and tid != r["winner"]
        ix = {t: j for j, t in enumerate(ids[i]) if j == 0 or t != tid}
        ref = [ix[t] for t in r["native"]]
        if ref:
            native.append([uniform_pass(int(a[ref].sum()), len(ref), min(8, len(ref)))
                           for a in flags[:, i]])
        other = [ix[t] for t in r["other"] if t != r["winner"]]
        same = [ix[t] for t in r["same"] if t != r["winner"]]
        if min(len(other), len(same)) < max(counts):
            continue
        assert not set(r["aliases"]).intersection(r["other"] + r["same"])
        assert len(set(same)) == len(same) and len(set(other)) == len(other)
        assert 0 not in same + other and ix[r["winner"]] not in same + other
        ordered = [sorted(pool, key=lambda j: (-data["final"][i, j], ids[i, j]))
                   for pool in (other, same)]
        sampled = [[pool[j] for j in draw_indices(len(pool), cfg["draw_seed"], r["id"], arm)]
                   for arm, pool in (("relation", other), ("same", sorted(same)))]
        if compact is not None:
            k = max(counts)
            wins = flags[SPEC.index("raw_peak"), i]
            final = data["final"][i]
            counts_row = dict(model=meta["model"], question_id=r["id"])
            for j, (source, pool) in enumerate((("relation", other), ("same", same))):
                counts_row[f"{source}_n"] = len(pool)
                counts_row[f"{source}_peak_wins"] = int(wins[pool].sum())
                counts_row[f"{source}_final_wins"] = int((final[0] > final[pool]).sum())
                counts_row[f"{source}_top_wins"] = int(wins[ordered[j][:k]].sum())
                counts_row[f"{source}_draw_wins"] = int(wins[sampled[j][:k]].sum())
            compact.append(counts_row)
        output = []
        for w in flags[:, i]:
            x, y = probabilities(w[other], counts), probabilities(w[same], counts)

            def top(pool):
                return np.array([float(w[pool[:k]].all()) for k in counts])

            output.append(np.array([
                contrast(x, y),
                contrast(top(ordered[0]), top(ordered[1])),
                contrast(x, top(same)),
                contrast(probabilities(w[[ix[t] for t in r["other"]]], counts),
                         probabilities(w[[ix[t] for t in r["same"]]], counts)),
                contrast(top(sampled[0]), top(sampled[1])),
            ]))
        results.append(output)
        row = dict(**meta, question_id=r["id"], split=r["split"], relation=r["relation"],
                   correct_token=tid, winner_token=r["winner"], canonical_token=r["canonical"],
                   n_relation=len(other), n_same=len(same), n_overlap=len(set(other) & set(same)))
        for label, pool in zip(("relation", "same"), sampled):
            row[label + "_draw"] = " ".join(str(ids[i, j]) for j in pool)
        for j, spec in enumerate(SPEC):
            for a, source in enumerate(("relation", "same")):
                row[spec + "_" + source] = round(output[j][0, -1, a], 9)
                row[spec + "_draw_" + source] = int(output[j][-1, -1, a])
        records.append(row)
    return np.array(results), records, np.array(native)


def summarize(root, cfg, model, arm, protocol_hash):
    folder = root / model
    data = dict(np.load(folder / f"{arm}.npz"))
    items = json.loads((folder / f"{arm}_items.json").read_text())
    run = json.loads((folder / f"{arm}_metadata.json").read_text())
    assert run["protocol_sha256"] == protocol_hash
    assert all(np.isfinite(data[k]).all() for k in SPEC)
    meta = dict(model=model, arm=arm)
    results, records, native = cases(items, data, cfg, meta)
    n = len(results)
    assert n and len(items) == len(data["ids"]) == len(set(r["id"] for r in items))
    counts = dict(**meta, records=len(items), failures=sum(r["group"] == "flip" for r in items),
                  noncontent=sum(not r["content_target"] for r in items),
                  native=len(native), paired=n, native_raw_peak=100 * native[:, 0].mean(),
                  native_ridge_peak=100 * native[:, 2].mean(),
                  alias_variant=sum(r["correct_token"] != r["canonical_token"] for r in records))
    summary = summarize_contrasts(results, meta, cfg, SPEC, RULES, cfg["decoy_counts"])
    return counts, summary, records


def summarize_contrasts(results, meta, cfg, specs, rules, sizes):
    n = len(results)
    # Bootstrap whole paired records. All contrasts reuse the same bootstrap weights.
    draws = np.random.default_rng(cfg["draw_seed"]).multinomial(
        n, np.full(n, 1/n), size=cfg["bootstrap"]) / n
    estimates = results.mean(axis=0) * 100
    sims = draws @ results.reshape(n, -1)
    sims = sims.reshape((len(draws),) + estimates.shape) * 100
    lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
    summary = []
    for j, spec in enumerate(specs):
        for a, rule in enumerate(rules):
            for h, k in enumerate(sizes):
                e = estimates[j, a, h]
                row = dict(**meta, score=spec, rule=rule, k=k, n=n)
                row.update({key: round(float(x), 6) for key, x in zip(COLS, e)})
                for idx in (0, 1, 2, 5):
                    row[COLS[idx] + "_lo"] = round(lo[j, a, h, idx], 6)
                    row[COLS[idx] + "_hi"] = round(hi[j, a, h, idx], 6)
                row["lost_count"] = round(n * e[3] / 100, 6)
                row["gained_count"] = round(n * e[4] / 100, 6)
                # For uniform draws this isolates excess turnover over within-bank repeats.
                row["extra_turnover"] = round(e[5] - (e[6] + e[7]) / 2, 6)
                assert np.isclose(e[2], e[3] - e[4])
                assert np.isclose(e[5], e[3] + e[4])
                assert np.isclose(row["extra_turnover"],
                                  100 * np.mean(results[:, j, a, h, 2] ** 2), atol=1e-5)
                summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("configs/popqa_decoys_20261227.json"))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--arms", nargs="+", default=["chat", "reference"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.protocol.read_text())
    counts, summary, records = [], [], []
    for model in args.models or cfg["models"]:
        for arm in args.arms:
            n, r, rows = summarize(args.root, cfg, model, arm, sha(args.protocol))
            counts.append(n)
            summary.extend(r)
            records.extend(rows)
            print(model, arm, n["paired"], "of", n["failures"], "failures")
            for x in r:
                if x["score"] == "raw_peak" and x["k"] == 8:
                    print(x["rule"], *(x[k] for k in ("relation", "same", "gap", "gap_lo",
                                                       "gap_hi", "lost_count", "gained_count")))
    out = args.output or args.root
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "populations.csv", counts)
    write_csv(out / "comparisons.csv", summary)
    write_csv(out / "paired_records.csv", records)


if __name__ == "__main__":
    main()
