"""Build paper figures, tables and LaTeX macros for the flip study.

Usage: PYTHONPATH=src python scripts/report_flip.py --protocol configs/flip_protocol_20261203.json \
           --runs outputs/flip/<model> ... --split validation,confirmation --paper paper/acl --report reports/flip_confirm.json
The stability, decoding and premise analyses have separate report scripts.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from flip_tables import edit_label, supplemental_tables, write_table
from analyze_flip_confirm import analyze, load  # noqa: E402
from trace_qa.flip import band_layers  # noqa: E402
from trace_qa.flip_figures import EDIT_KEYS, REF, render_figures  # noqa: E402

SHORT = {"Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B", "Llama-3.2-3B-Instruct": "Llama-3.2-3B",
         "Llama-3.1-8B-Instruct": "Llama-3.1-8B", "Qwen3-4B": "Qwen3-4B", "Qwen3-8B": "Qwen3-8B"}
ORDER = list(SHORT)
ORDER_SHORT = [SHORT[n] for n in ORDER]

TAG = {"Qwen2.5-0.5B": "Q2.5-0.5B", "Llama-3.2-3B": "L3.2-3B",
       "Llama-3.1-8B": "L3.1-8B", "Qwen3-4B": "Q3-4B", "Qwen3-8B": "Q3-8B"}

INTERVENTIONS = [("mean_center_late_mlp", "Late-MLP centering"), ("prior_0.5", r"Prior $\alpha{=}.5$"),
                 ("prior_1.0", r"Prior $\alpha{=}1$"), ("layer_contrast_0.5", r"Contrast $\alpha{=}.5$"),
                 ("layer_contrast_1.0", r"Contrast $\alpha{=}1$")]


def pool_stats(run, split, changes=None):
    rows = [json.loads(l) for s in split.split(",") for l in open(Path(run) / f"pools_{s}.jsonl")]
    ev = [r["evaluation"] for r in rows]
    greedy = np.array([e["selection"]["greedy"]["em"] for e in ev], dtype=bool)
    if changes is not None:
        for key in ("ll_mean", "ll_sum"):
            picks = [e["selection"][key] for e in ev]
            correct = np.array([pick["em"] for pick in picks], dtype=bool)
            switched = [(row["candidates"][0], row["candidates"][pick["index"]])
                        for row, pick in zip(rows, picks) if pick["index"] != 0]
            gains = int(np.sum(correct & ~greedy))
            losses = int(np.sum(greedy & ~correct))
            by_length = [0, 0, 0]
            for greedy_answer, replacement in switched:
                delta = len(replacement["answer_token_ids"]) - len(greedy_answer["answer_token_ids"])
                group = 0 if delta < 0 else 2 if delta > 0 else 1
                by_length[group] += int(replacement["em"]) - int(greedy_answer["em"])
            if sum(by_length) != gains - losses:
                raise ValueError(f"Length breakdown disagrees with selection counts for {run} {key}")
            changes[key] = {"gains": gains, "losses": losses, "net": gains - losses,
                            "by_length": by_length}
    covered = np.array([e["covered"] for e in ev], dtype=bool)
    return {"n": len(rows), "greedy_em": greedy.mean(), "coverage": covered.mean(),
            "coverage_given_wrong": covered[~greedy].mean(),
            "ll_mean_em": np.mean([e["selection"]["ll_mean"]["em"] for e in ev]),
            "ll_sum_em": np.mean([e["selection"]["ll_sum"]["em"] for e in ev])}


SUPP_INTERVENTIONS = [("greedy_rep1.2", r"Rep.\ pen.\ 1.2"), ("dola_high", "DoLa high"),
                      ("dola_low", "DoLa low")]
PROBE_MODES = [("S1", "S1 (post-hoc)"), ("S2_lin", "S2 linear"), ("S2_mlp", "S2 MLP")]


def fmt(x, d=2):
    body = f"{abs(x):.{d}f}"
    return "$-$" + body if round(x, d) < 0 else body


def ifmt(x):
    return fmt(float(x), 0)


def sfmt(x, d=2):
    r = round(x, d) or 0.0
    return ("$-$" if r < 0 else "+" if r > 0 else "") + f"{abs(r):.{d}f}"


def sci(x):
    exp = int(f"{x:.0e}".split("e")[1])
    mant = float(f"{x:.0e}".split("e")[0])
    return f"${mant:g}\\times10^{{{exp}}}$"


def pfmt(p):
    return r"$<$.001" if p < 1e-3 else f"{p:.3f}".lstrip("0")


def appendix_table(results, runs, path, protocol):
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr|rrrr|rrr|rrrrr@{}}",
        r"\firstline",
        r"\headcell{Model} & \headcell{Miss} & \multicolumn{4}{c}{Fitted lens} & \multicolumn{3}{c}{Raw lens}"
        r" & \multicolumn{5}{c}{Final preference and attribution} \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}\cmidrule(lr){10-14}",
        r"& & MSE & $C$ & $F$ & $E$ & $C$ & $F$ & $E$ & Block & Read & Direct & Late & $\rho$ \\",
        r"\midrule",
    ]
    for r, run in zip(results, runs):
        rep = json.load(open(Path(run) / "fit_report.json"))["lens_report"]
        rel = np.mean([rep[l]["holdout_mse"] / rep[l]["holdout_y_power"] for l in r["mid_layers"]])
        raw = r["raw_lens"]
        late = r["H1"]["late_share"]
        cells = [SHORT[r["model"]], str(r["excluded"].get("not_covered", 0)), fmt(rel),
                 fmt(r["H2"]["mean"]), fmt(r["H3"]["mean"]), spp(r["H6"]["excess"], 1), fmt(raw["control_mid_cf"]),
                 fmt(raw["flip_mid_cf"]), spp(raw["H6"]["excess"], 1),
                 f"{min(r['late_layers'])}/{r['n_layers']}", fmt(100*r["readable_before_late"]["lens"], 1),
                 fmt(100*(1-late), 1), fmt(100*late, 1), fmt(r["H4"]["rho"])]
        if len(lines) > 6 and cells[0] in ("Llama-3.2-3B", "Qwen3-4B"):
            lines.append(r"\groupline")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\lastline", r"\end{tabular*}"]
    Path(path).write_text("\n".join(lines) + "\n")


def load_supp(runs):
    out = {}
    for run in runs:
        name = Path(run).name
        probe = json.load(open(Path(run) / "probe_results.json"))
        dola = json.load(open(Path(run) / "dola_results.json"))
        out[name] = {"probe": probe, "dola": dola, "dir": run}
    return out


def states_paths(supp):
    """The hidden-state archives that exist. Extraction is expensive, so it runs separately and
    a model without an archive is simply left out of the figure rather than failing the build."""
    out = {}
    for name, s in supp.items():
        p = Path(s["dir"]) / "hidden_states.npz"
        if p.exists():
            out[name] = p
    return out


def repair_table(results, pools, supp, changes, path):
    """Keep candidate coverage, full-answer outcomes and decoding baselines together."""
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l|rrr|rr|rrr|rrrr|rr|rrr@{}}",
        r"\firstline",
        r"\headcell{Model} & \multicolumn{3}{c}{Pool (\%)} & \multicolumn{2}{c}{EM (\%)}"
        r" & \multicolumn{3}{c}{Sum} & \multicolumn{4}{c}{Answer probe}"
        r" & \multicolumn{2}{c}{Prompt MLP} & \multicolumn{3}{c}{Decoding net} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-13}"
        r"\cmidrule(lr){14-15}\cmidrule(lr){16-18}",
        r"& Base & All & Err. & Mean & Sum & Gain & Loss & \bluehead{Net} & AUC & Gain & Loss & \bluehead{Net} & AUC & \bluehead{Net} & Rep. & High & Low \\",
        r"\midrule",
    ]
    extra = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l|rrr|rrrr|rrrr|rrr@{}}",
        r"\firstline",
        r"\headcell{Model} & \multicolumn{3}{c}{Mean score} & \multicolumn{4}{c}{Prompt linear}"
        r" & \multicolumn{4}{c}{Prompt MLP} & \multicolumn{3}{c}{Decoding EM (\%)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-15}",
        r"& Gain & Loss & Net & AUC & Gain & Loss & Net & AUC & Gain & Loss & Net & Rep. & High & Low \\",
        r"\midrule",
    ]
    length = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l|rrr|rrr@{}}",
        r"\firstline",
        r"\headcell{Model} & \multicolumn{3}{c}{Sum} & \multicolumn{3}{c}{Mean} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"& Short & Same & Long & Short & Same & Long \\",
        r"\midrule",
    ]
    by_length = []
    for index, r in enumerate(results):
        p = pools[r["model"]]
        s = supp.get(r["model"])
        name = SHORT[r["model"]]
        cells = [name]
        cells += [f"{100 * p[k]:.1f}" for k in
                  ("greedy_em", "coverage", "coverage_given_wrong", "ll_mean_em", "ll_sum_em")]
        scores = changes[r["model"]]
        others = [name]
        lengths = []
        for key, dest in (("ll_sum", cells), ("ll_mean", others)):
            q = scores[key]
            dest.extend([str(q["gains"]), str(q["losses"]), sfmt(q["net"], 0)])
            lengths.extend(q["by_length"])
        by_length.append(lengths)
        if s:
            probe, decoder = s["probe"], s["dola"]
            for key, dest, detail in (("S1", cells, True), ("S2_mlp", cells, False),
                                      ("S2_lin", others, True), ("S2_mlp", others, True)):
                dest.append(f"{probe[key]['test_auc']:.3f}")
                if detail:
                    dest.extend(str(probe[key][field]) for field in ("flip_gained", "control_lost"))
                dest.append(sfmt(probe[key]["net"], 0))
            cells.extend(sfmt(decoder[k]["net"], 0) for k, _ in SUPP_INTERVENTIONS)
            others.extend(f"{100 * decoder[k]['em']:.1f}" for k, _ in SUPP_INTERVENTIONS)
        else:
            cells += ["--"] * 9
            others += ["--"] * 11
        for table, fields in ((lines, cells), (extra, others), (length, [name, *map(ifmt, lengths)])):
            if index and name in ("Llama-3.2-3B", "Qwen3-4B"):
                table.append(r"\groupline")
            table.append(" & ".join(fields) + r" \\")
    totals = np.sum(by_length, axis=0)
    length.extend([r"\midrule", "All & " + " & ".join(ifmt(x) for x in totals) + r" \\"])
    for rows, dest in [(lines, Path(path)), (extra, Path(path).with_name("flip_baselines.tex")),
                       (length, Path(path).with_name("flip_length.tex"))]:
        write_table(dest, rows)


def spp(x, d=0):
    """Signed points, LaTeX minus, with an explicit `+` so the sign is never implicit."""
    v = 100 * x
    if abs(v) < 0.5 * 10 ** -d:
        return f"{0:.{d}f}"
    return ("$-$" if v < 0 else "+") + f"{abs(v):.{d}f}"


def two_dataset_table(results, popqa, path):
    by_name = {r["model"]: r for r in popqa}

    def mark(r, key):
        return r"$^{*}$" if r["holm"].get(key, 1) < 0.05 else ""

    def sample(r):
        if r is None:
            return ["--", "--"]
        return [f"{r['n_flip']}/{r['n_control']}", fmt(r["H2"]["mean"]) + mark(r, "H2")]

    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l|rr|rr|rrr|rrr@{}}",
        r"\firstline",
        r"\headcell{Model} & \multicolumn{2}{c}{TriviaQA} & \multicolumn{2}{c}{PopQA}"
        r" & \multicolumn{3}{c}{Popularity} & \multicolumn{3}{c}{Flip rate (\%)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        r"& Counts & Control & Counts & Control & $\Delta s$ & $\rho$ & Residual & Low & Mid & High \\",
        r"\midrule",
    ]
    for r in results:
        q = by_name.get(r["model"])
        cells = [SHORT[r["model"]]] + sample(r) + sample(q)
        if q is None:
            cells += ["--"] * 6
        else:
            gap = q["P1"]["median_log10_spop_flip"] - q["P1"]["median_log10_spop_control"]
            cells += [fmt(gap) + mark(q, "P1"), fmt(q["P2"]["rho"]), fmt(q["P3"]["flip_mean_residual"])]
            cells.extend(f"{100 * q['terciles'][k]['flip_rate']:.0f}" for k in ("low", "mid", "high"))
        if len(lines) > 6 and cells[0] in ("Llama-3.2-3B", "Qwen3-4B"):
            lines.append(r"\groupline")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\lastline", r"\end{tabular*}"]
    Path(path).write_text("\n".join(lines) + "\n")


def edit_detail_table(results, path):
    """Each model's gains, losses and net change, followed by column totals."""
    if not results:
        return
    names = [SHORT[r["model"]] for r in results] + ["All models"]
    groups = [rf"\multicolumn{{3}}{{c}}{{{name}}}" for name in names]
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lr" + "|rrr" * len(names) + r"@{}}",
             r"\firstline",
             r"\headcell{Edit} & \headcell{$\alpha$} & " + " & ".join(groups) + r" \\",
             "".join(rf"\cmidrule(lr){{{i}-{i+2}}}" for i in range(3, 3 * len(names) + 2, 3)),
             r"& & " + " & ".join([r"Gain & Loss & \bluehead{Net}"] * len(names)) + r" \\",
             r"\midrule"]
    for key in EDIT_KEYS:
        name, alpha = edit_label(key, lines)
        rows = [r["H5"][key] for r in results]
        counts = np.array([[r["flip_gained"], r["control_lost"], r["net"]] for r in rows])
        if not np.array_equal(counts[:, 0] - counts[:, 1], counts[:, 2]):
            raise ValueError(f"Inconsistent edit counts for {key}")
        cells = [name, alpha]
        for gain, loss, net in [*counts, counts.sum(0)]:
            value = sfmt(net, 0)
            cells.extend([str(gain), str(loss), rf"\textbf{{{value}}}" if net > 0 else value])
        lines.append(" & ".join(cells) + r" \\")
    write_table(path, lines)


def per_item_cell(run, split, mid):
    """Per-item mid-band quantities for one model x dataset cell, restricted to trials where
    the answer sits in the pool at all (the protocol's own filter)."""
    rows, _ = load(run, split)
    flip = [r for r in rows if r["group"] == "flip"]
    ctrl = [r for r in rows if r["group"] == "control"]
    midmean = lambda r, k: float(np.mean([r[k][l] for l in mid]))
    return {"ctrl_cf": np.array([midmean(r, "lens_cf") for r in ctrl]),
            "flip_cf": np.array([midmean(r, "lens_cf") for r in flip]),
            "flip_c": np.array([float(np.mean([r["lens_cw"][l] for l in mid]) > 0) for r in flip]),
            "flip_f": np.array([float(np.mean([r["lens_wf"][l] for l in mid]) < 0) for r in flip])}


def regime_table(cells, path):
    """Show the denominators, joint leads and control-referenced margins."""
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}ll|rr|rrrr|rrrr|rr@{}}",
        r"\firstline",
        r"\headcell{Model} & \headcell{Dataset} & \multicolumn{2}{c}{Questions}"
        r" & \multicolumn{4}{c}{Margin over foil} & \multicolumn{4}{c}{Leads over winner (\%)}"
        r" & \multicolumn{2}{c}{Excess (pp)} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(l){13-14}",
        r"& & Flip & Ctrl & $C$ & $F$ & $\delta$ & $F/C$ & \rosehead{Correct} & \bluehead{Foil} & Both & Neither & $E$ & 90\% CI \\",
        r"\midrule",
    ]
    keys = sorted(cells, key=lambda k: (not k[0].startswith("Qwen3"), ORDER_SHORT.index(k[0]),
                                        k[1] != "TriviaQA"))
    prev = None
    for name, dataset in keys:
        c = cells[name, dataset]
        if prev and name != prev:
            lines.append(r"\groupline")
        count = sum(key[0] == name for key in keys)
        model = name if count == 1 else (rf"\multirow{{{count}}}{{*}}{{{name}}}" if name != prev else "")
        prev = name
        item = c["item"]
        ratio, excess = c["point"]
        weak = r"$^{*}$" if c["weak"] else ""
        small = r"$^{*}$" if c["small_excess"] else ""
        a, b = item["flip_c"].astype(bool), item["flip_f"].astype(bool)
        rates = [fmt(100 * x.mean(), 1) for x in (a, b, a & b, ~(a | b))]
        lower, upper = c["excess_ci90"]
        interval = rf"[{fmt(100 * lower, 1)}, {fmt(100 * upper, 1)}]"
        row = [model, dataset, str(len(a)), str(len(item["ctrl_cf"])),
               fmt(item["ctrl_cf"].mean()), fmt(item["flip_cf"].mean()) + weak,
               fmt(c["bound"]), fmt(ratio, 2), *rates, spp(excess / 100, 1) + small, interval]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\lastline", r"\end{tabular*}"]
    Path(path).write_text("\n".join(lines) + "\n")


def pct_range(xs, d=0):
    xs = list(xs)
    return f"{fmt(min(xs), d)}\\%--{fmt(max(xs), d)}\\%"


def signed_range(xs, d=2):
    xs = list(xs)
    return f"{fmt(min(xs), d)}--{fmt(max(xs), d)}"


def supp_macros(supp, popqa):
    m = {}
    probes = [supp[n]["probe"] for n in ORDER if n in supp]
    dolas = [supp[n]["dola"] for n in ORDER if n in supp]
    if probes:
        m["SuppModels"] = str(len(probes))
        m["SOneAucRange"] = f"{min(p['S1']['test_auc'] for p in probes):.2f}--" \
                            f"{max(p['S1']['test_auc'] for p in probes):.2f}"
        m["STwoMlpAucRange"] = f"{min(p['S2_mlp']['test_auc'] for p in probes):.2f}--" \
                               f"{max(p['S2_mlp']['test_auc'] for p in probes):.2f}"
        m["ExcessRange"] = f"{min(p['S1_minus_S2mlp_excess']['mean'] for p in probes):.2f}--" \
                           f"{max(p['S1_minus_S2mlp_excess']['mean'] for p in probes):.2f}"
        m["ExcessMaxP"] = pfmt(max(p['S1_minus_S2mlp_excess']['p_one_sided'] for p in probes))
        m["ProbeNetNegative"] = "yes" if all(p[k]["net"] < 0 for p in probes for k in ("S1", "S2_lin", "S2_mlp")) else "no"
        m["SOneExcessRange"] = f"{min(p['S1']['excess'] for p in probes):.2f}--" \
                               f"{max(p['S1']['excess'] for p in probes):.2f}"
        m["STwoMlpExcessRange"] = f"{min(p['S2_mlp']['excess'] for p in probes):.2f}--" \
                                  f"{max(p['S2_mlp']['excess'] for p in probes):.2f}"
        m["SOneNetRange"] = signed_range((p["S1"]["net"] for p in probes), 0)
        m["STwoLinNetRange"] = signed_range((p["S2_lin"]["net"] for p in probes), 0)
        m["STwoMlpNetRange"] = signed_range((p["S2_mlp"]["net"] for p in probes), 0)
        m["ProbeAccDropRange"] = f"{min(100 * (p['S1']['greedy_accuracy'] - p['S1']['accuracy']) for p in probes):.1f}--" \
                                 f"{max(100 * (p['S1']['greedy_accuracy'] - p['S1']['accuracy']) for p in probes):.1f}"
        m["ProbeTrainCandidates"] = f"{probes[0]['train_candidates']:,}".replace(",", "{,}")
        m["ProbeTrainQuestions"] = f"{probes[0]['n_train_questions']:,}".replace(",", "{,}")
        best = max((supp[n] for n in ORDER if n in supp),
                   key=lambda s: s["probe"]["S1"]["test_auc"])
        m["ProbeScatterModel"] = TAG[SHORT[Path(best["dir"]).name]]
        m["ProbeScatterAuc"] = f"{best['probe']['S1']['test_auc']:.3f}"
        if REF in states_paths(supp):
            m["HiddenRefModel"] = SHORT[REF]
        gains = [p[k]["flip_gained"] for p in probes for k in ("S1", "S2_lin", "S2_mlp")]
        losses = [p[k]["control_lost"] for p in probes for k in ("S1", "S2_lin", "S2_mlp")]
        m["ProbeLedgerGainRange"] = f"{min(gains)}--{max(gains)}"
        m["ProbeLedgerLossRange"] = f"{min(losses)}--{max(losses)}"
    if dolas:
        nets = [v["net"] for d in dolas for v in d.values() if isinstance(v, dict)]
        m["DolaBestNet"] = ifmt(max(nets))
        m["DolaNetRange"] = signed_range(nets, 0)
        m["DolaNetNegative"] = "yes" if all(n < 0 for n in nets) else "no"
    if popqa:
        p1pass = [r for r in popqa if r["holm"].get("P1", 1) < 0.05]
        m["NumPopqaModels"] = str(len(popqa))
        m["NumPOnePass"] = str(len(p1pass))
        m["POneMinP"] = pfmt(min(r['P1']['p'] for r in popqa))
        m["POneGapRange"] = f"{min(r['P1']['median_log10_spop_control'] - r['P1']['median_log10_spop_flip'] for r in p1pass):.2f}--" \
                            f"{max(r['P1']['median_log10_spop_control'] - r['P1']['median_log10_spop_flip'] for r in p1pass):.2f}"
        gates = [r for r in popqa if r["holm"].get("H2", 1) < 0.05]
        m["NumPopqaGatePass"] = str(len(gates))
        if gates:
            m["PopqaControlMidRange"] = signed_range((r["H2"]["mean"] for r in gates))
            m["PopqaFlipMidLensRange"] = signed_range((r["H3"]["mean"] for r in gates))
        supp_models = [r for r in gates if r["holm"].get("H3", 1) >= 0.05]
        weak_models = [r for r in gates if r["holm"].get("H3", 1) < 0.05]
        m["NumRegimeSuppressed"] = str(len(supp_models))
        m["RegimeSuppressedModels"] = " and ".join(SHORT[r["model"]] for r in supp_models)
        if supp_models:
            m["RegimeSuppressedHThreeRange"] = signed_range(r["H3"]["mean"] for r in supp_models)
            m["RegimeSuppressedShareRange"] = pct_range(
                100 * r["H3"]["mean"] / r["H2"]["mean"] for r in supp_models)
            m["RegimeSuppressedHSixRange"] = signed_range(r["H6"]["excess"] for r in supp_models)
            pts = [100 * r["H6"]["excess"] for r in supp_models]
            m["RegimeSuppressedHSixPts"] = f"{min(pts):.0f}--{max(pts):.0f}"
        if weak_models:
            m["RegimeWeakModels"] = " and ".join(SHORT[r["model"]] for r in weak_models)
            m["RegimeWeakHThreeRange"] = signed_range(r["H3"]["mean"] for r in weak_models)
            m["RegimeWeakHSixRange"] = signed_range(r["H6"]["excess"] for r in weak_models)
            m["RegimeWeakShareRange"] = pct_range(100 * r["H3"]["mean"] / r["H2"]["mean"] for r in weak_models)
        high = [r["terciles"]["high"]["flip_rate"] for r in popqa]
        low = [r["terciles"]["low"]["flip_rate"] for r in popqa]
        m["PopqaFlipHighRange"] = f"{100 * min(high):.0f}--{100 * max(high):.0f}"
        m["PopqaFlipLowRange"] = f"{100 * min(low):.0f}--{100 * max(low):.0f}"
        m["PopqaFlipMidTercile"] = f"{100 * min(r['terciles']['mid']['flip_rate'] for r in popqa):.0f}--" \
                                 f"{100 * max(r['terciles']['mid']['flip_rate'] for r in popqa):.0f}"
        m["PTwoRhoRange"] = signed_range((r["P2"]["rho"] for r in popqa))
        m["PThreeSlopeRange"] = signed_range((r["P3"]["slope"] for r in popqa))
        m["PThreeResidRange"] = signed_range((r["P3"]["flip_mean_residual"] for r in popqa))
        m["NumFlipRateDrops"] = str(sum(1 for r in popqa
                                        if r["terciles"]["high"]["flip_rate"] < r["terciles"]["low"]["flip_rate"]))
    return m


def macros(results, pools, path):
    rng = lambda xs, d=2, pct=False: (f"{100 * min(xs):.0f}--{100 * max(xs):.0f}\\%" if pct
                                      else f"{fmt(min(xs), d)}--{fmt(max(xs), d)}")
    gated = [r for r in results if r["holm"].get("H2", 1) < 0.05]
    net = {k: [r["H5"][k]["net"] for r in results] for k, _ in INTERVENTIONS}
    m = {"NumModels": str(len(results)),
         "FlipCoverage": rng([pools[r["model"]]["coverage_given_wrong"] for r in results], pct=True),
         "LateShareRange": rng([r["H1"]["late_share"] for r in results], pct=True),
         "PriorRhoRange": rng([r["H4"]["rho"] for r in results]),
         "NumGatePass": str(len(gated)),
         "NumFlipItems": str(sum(r["n_flip"] for r in results)),
         "NumControlItems": str(sum(r["n_control"] for r in results)),
         "MaxDLAError": sci(max(r["max_dla_error"] for r in results)),
         "BestNet": ifmt(max(max(v) for v in net.values())),
         "BestAllEditNet": ifmt(max(r["H5"][k]["net"] for r in results for k in EDIT_KEYS)),
         "AllNetNegative": "yes" if all(r["H5"][k]["net"] < 0 for r in results for k in EDIT_KEYS) else "no",
         "NumGateFail": str(len(results) - len(gated)),
         "ExclusionNote": "; ".join(
             f"{SHORT[r['model']]}: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sorted(r["excluded"].items()))
             for r in results)}
    if gated:
        m["ControlMidRange"] = rng([r["H2"]["mean"] for r in gated])
        m["FlipMidRange"] = rng([r["H3"]["mean"] for r in gated])
        m["CorrectAheadRange"] = rng([r["H6"]["p_correct_ahead"] for r in gated], pct=True)
        m["FoilAheadRange"] = rng([r["H6"]["p_foil_ahead"] for r in gated], pct=True)
        m["ControlFoilAheadRange"] = rng([r["H6"]["control_p_foil_ahead"] for r in gated], pct=True)
        m["ReadableRange"] = rng([r["readable_before_late"]["lens"] for r in gated], pct=True)
        m["FlipMidCWRange"] = rng([r["readable_before_late"]["lens_mid_cw"] for r in gated])
        m["TriviaLeadShareRange"] = pct_range(100 * r["H3"]["mean"] / r["H2"]["mean"] for r in gated)
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--split", default="validation,confirmation")
    parser.add_argument("--supp-runs", nargs="*", default=[],
                        help="outputs/flip_supp/<model> dirs with probe_results.json and dola_results.json")
    parser.add_argument("--popqa-report", help="outputs/analysis/popqa.json from analyze_flip_popqa.py")
    parser.add_argument("--popqa-runs", nargs="*", default=[],
                        help="outputs/flip_popqa/<model> dirs; supplies per-item rows for the regime table and lead profiles")
    parser.add_argument("--paper", required=True, help="directory receiving figures/, tables/, generated/")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    protocol = json.load(open(args.protocol))
    runs = sorted(args.runs, key=lambda r: ORDER.index(Path(r).name))
    margins = protocol.get("tost_margin") or {}
    results, pools, changes = [], {}, {}
    for run in runs:
        name = Path(run).name
        if args.split != "discovery" and name not in margins:
            raise SystemExit(f"No frozen margin for {name}")
        r = analyze(run, args.split, protocol, margins.get(name))
        r["model"] = name
        results.append(r)
        changes[name] = {}
        pools[name] = pool_stats(run, args.split, changes[name])
    out = Path(args.paper)
    for sub in ("figures", "tables", "generated"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    m = macros(results, pools, out / "generated/flip_macros.tex")
    appendix_table(results, runs, out / "tables/flip_appendix.tex", protocol)
    supp = load_supp(sorted(args.supp_runs, key=lambda r: ORDER.index(Path(r).name))) if args.supp_runs else {}
    popqa = json.load(open(args.popqa_report)) if args.popqa_report else []
    popqa.sort(key=lambda r: ORDER.index(r["model"]))
    pop_dirs = {Path(d).name: d for d in args.popqa_runs or ()}
    for r in popqa:
        if r["model"] in pop_dirs:
            r["run"] = pop_dirs[r["model"]]
    repair_table(results, pools, supp, changes, out / "tables/flip_repair.tex")
    two_dataset_table(results, popqa, out / "tables/flip_twodataset.tex")
    edit_detail_table(results, out / "tables/flip_editcost.tex")
    edit_detail_table(popqa, out / "tables/flip_editdetail.tex")
    supplemental_tables(results, supp, out / "tables")
    if args.split == ",".join(protocol["confirmatory_splits"]):
        render_figures(results, popqa, states_paths(supp), out / "figures")
    cells = {}
    if args.popqa_runs:
        for dataset, table, dirs in (("TriviaQA", results, runs),
                                     ("PopQA", popqa, args.popqa_runs)):
            by_name = {Path(d).name: d for d in dirs}
            for r in table:
                name = r["model"]
                if r["holm"].get("H2", 1.0) >= 0.05 or name not in by_name:
                    continue
                rows, _ = load(by_name[name], args.split)
                mid = band_layers(len(rows[0]["lens_cf"]), *protocol["mid_band_depth"])
                item = per_item_cell(by_name[name], args.split, mid)
                cells[(SHORT[name], dataset)] = {
                    "model": SHORT[name], "dataset": dataset,
                    "weak": r["holm"].get("H3", 1.0) < 0.05,
                    "small_excess": r["holm"].get("H6", 1.0) < 0.05,
                    "item": item, "bound": r["H3"]["margin"],
                    "excess_ci90": r["H6"]["ci90"],
                    "point": (item["flip_cf"].mean() / item["ctrl_cf"].mean(),
                              100 * (item["flip_c"].mean() - item["flip_f"].mean()))}
        if cells:
            regime_table(cells, out / "tables/flip_regime.tex")
    extra = supp_macros(supp, popqa)
    m.update(extra)
    Path(out / "generated/flip_macros.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"split": args.split, "protocol": protocol["protocol_id"], "pools": pools, "macros": m,
               "results": [{k: v for k, v in r.items() if k != "curves"} for r in results],
               "popqa": popqa},
              open(args.report, "w"), indent=1, default=float)
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
