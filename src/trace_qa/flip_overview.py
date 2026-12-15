"""The framework uses one archived flip and two whole-dataset results."""

import json
from pathlib import Path

import numpy as np

from .flip_leads import _lead_map
from .flip_typeset import Plate

EXAMPLE = "sfq_17203"
TOKENS = {"correct": (["Th", "ailand"], [1001, 25178]),
          "winner": (["China"], [22282]),
          "foil": (["Viet", "nam"], [94054, 12400])}


def _example(result):
    """Validate the illustration against the actual candidate pool and first-token IDs."""
    run = Path(result["run"])

    def get_record(kind):
        with (run / f"{kind}_confirmation.jsonl").open() as source:
            return next(q for q in map(json.loads, source) if q["question_id"] == EXAMPLE)

    pool, trace = get_record("pools"), get_record("trace")
    if trace["group"] != "flip" or pool["question"] != "Chang Beer originates from which country?":
        raise ValueError("Unexpected framework example")
    for role, (parts, ids) in TOKENS.items():
        cand = next(c for c in pool["candidates"] if c["answer_token_ids"] == ids)
        greedy = any(s["kind"] == "greedy" for s in cand["sources"])
        if (cand["text"] != "".join(parts) or trace[role] != ids[0]
                or bool(cand["em"]) != (role == "correct") or greedy != (role == "winner")):
            raise ValueError(f"Stale tokenization for {role}")
    return trace


def _candidates(p):
    """Candidate branches supply token identities for a separate prompt-only pass."""
    p.title(2, "a", "Candidate pool")
    p.text(2, 24, "Where is Chang Beer from?", 9.2, style=r"\itshape")
    p.line(57, 31, 57, 38, "ink", .62, "->")
    p.rect(10, 39, 96, 17, "neutral", "rule", .5)
    p.text(58, 47.5, "Frozen Qwen3-8B", 8.9, align="center", style=r"\bfseries")
    p.route([(10, 47.5), (5, 47.5), (5, 142)], "ink", .65)
    p.text(16, 68, "Greedy + 36 character cues", 8.2, "muted")
    for y, role, label, fill, edge, dark, w in [
            (88, "correct", r"correct $c$", "pink", "rose", "berry", 17),
            (115, "winner", r"winner $w$", "neutral", "grey", "ink", 45),
            (142, "foil", r"foil $f$", "blue", "sky", "sea", 23)]:
        p.line(5, y, 16, y, "ink", .62, "->")
        p.rect(18, y - 8, w, 16, fill, edge, .55)
        words = TOKENS[role][0]
        p.text(18 + w/2, y, words[0], 9.3, "ink", "center", r"\bfseries")
        if len(words) > 1:
            p.rect(19.5 + w, y - 8, 43.5 - w, 16, "white", "rule", .5)
            p.text(41.25 + w/2, y, words[1], 9, "ink", "center")
        p.text(71, y, label, 8.8, dark)
    p.text(2, 165, "Trace the first tokens", 8.5, "muted", style=r"\itshape")


def _backbone(p):
    """Each box denotes the combined residual update, with a skip and a readout tap."""
    p.title(130, "b", "Trace the uncued prediction")
    p.text(130, 21, "Last prompt position", 8.2, "muted")
    p.text(302, 21, "Blocks 15–25", 8.2, "plum", "right")
    p.rect(174, 28, 84, 31, "lilac!78!white")
    for i, (left, k) in enumerate(zip([130, 176, 220, 264], [1, 15, 25, 36])):
        middle = i in (1, 2)
        stroke = "plum" if middle else "sea"
        plus = left+33
        p.rect(left+4, 38, 22, 15, "white" if middle else "ice", stroke, .55)
        p.text(left+15, 45.5, rf"$\Delta h_{{{k}}}$", 8.4, "ink", "center")
        p.route([(left, 45.5), (left, 32), (plus, 32), (plus, 41.8)], "ink", .55, "->")
        p.line(left, 45.5, left+4, 45.5, "ink", .55)
        p.line(left+26, 45.5, plus-3, 45.5, "ink", .55)
        p.commands.append(rf"\draw[draw=ink,fill=white,line width=.55bp] ({plus},45.5) circle[radius=3bp];")
        p.line(plus-1.65, 45.5, plus+1.65, 45.5, "ink", .5)
        p.line(plus, 43.85, plus, 47.15, "ink", .5)
        if i < 3:
            p.line(plus+3, 45.5, [176, 220, 264][i], 45.5, "ink", .65, "dotted,->")
        p.line(plus, 48.6, plus, 58, "muted", .5, "->")
    p.rect(131, 59, 171, 13, "neutral", "rule", .45)
    p.text(137, 65.5, "Fitted lens", 8.6, style=r"\bfseries")
    p.text(294, 65.5, r"$x_\ell \;\longrightarrow\; A_\ell x_\ell \;\longrightarrow\; z_\ell$", 8.7, align="right")


def _lens(p, trace, mid):
    """Relative logits under the original prompt. Neither branch has been supplied."""
    p.text(130, 24, "Margin over China (logits)", 8.4)
    p.key(237, 24, "Middle layers", "lilac", "violet")
    x = np.linspace(149, 299, 36)
    y = lambda v: 56 - 2.4*v
    if list(mid) != list(range(14, 25)):
        raise ValueError("Unexpected middle blocks for the reference model")
    p.rect((x[13]+x[14])/2, y(6), 11*(x[1]-x[0]), y(-16)-y(6), "lilac!80!white")
    for v in (5, 0, -5, -10, -15):
        p.line(x[0], y(v), x[-1], y(v), "grey" if v == 0 else "grid", .55 if v == 0 else .36)
        p.text(x[0]-4, y(v), ("$-$" if v < 0 else "")+str(abs(v)), 7.5, "muted", "right")
    for k in [1, 8, 15, 25, 30, 36]:
        p.text(x[k-1], 100, str(k), 7.7, "muted", "center")
    p.text(224, 111, "Transformer block", 8.1, "muted", "center")
    for values, stroke, extra in [(np.asarray(trace["lens_cw"]), "berry", ""),
                                  (-np.asarray(trace["lens_wf"]), "sea", "dash pattern=on 3bp off 1.5bp")]:
        if len(values) != len(x) or not np.all((-16 <= values) & (values <= 6)):
            raise ValueError("Unexpected layer range for the framework example")
        p.route(zip(x, y(values)), stroke, 1.15, extra)
    for pos, txt, color, extra in [(164, "Th", "berry", ""), (226, "Viet", "sea", "dashed")]:
        p.line(pos, 35, pos+17, 35, color, 1.2, extra)
        p.text(pos+21, 35, txt, 8.3, color, style=r"\bfseries")


def _comparison(p, trace, mid):
    p.title(321, "c", "Paired comparison")
    p.text(321, 23, "Mean lead at blocks 15–25", 8.5, "muted")
    a = np.mean(np.asarray(trace["lens_cw"])[mid])
    b = -np.mean(np.asarray(trace["lens_wf"])[mid])
    for y, txt, v, fill, edge, ink in [
            (41, r"Th vs.\ China", a, "blush", "rose", "berry"),
            (62, r"Viet vs.\ China", b, "ice", "sky", "sea")]:
        p.rect(322, y-8, 129, 16, fill)
        p.rect(322, y-8, 1.9, 16, edge)
        p.text(329, y, txt, 8.9, ink)
        p.text(445, y, ("$-$" if v < 0 else "+")+f"{abs(v):.2f}", 9, ink, "right", r"\bfseries")
    score = int(a > 0) - int(b > 0)
    outcome = {1: "Correct only", -1: "Foil only", 0: "Tied indicators"}[score]
    p.line(386.5, 71, 386.5, 80, "ink", .62, "->")
    p.rect(322, 81, 129, 18, "neutral", "rule", .48)
    p.text(328, 90, outcome, 9.0, style=r"\bfseries")
    p.text(445, 90, f"$d_i={score:+d}$", 9, align="right")
    p.text(323, 111, "Foil only", 8.4, "muted")
    p.text(449, 111, "$-1$", 8.3, "muted", "right")
    p.text(323, 125, "Both or neither", 8.4, "muted")
    p.text(449, 125, "0", 8.3, "muted", "right")
    p.line(322, 135, 451, 135, "rule", .55)
    p.text(322, 146, "Across flips", 8.7, style=r"\bfseries")
    p.text(322, 162, "Excess (pp)", 8.4, "muted")
    p.text(449, 162, r"$100\,\sum_i d_i/n$", 8.6, align="right")


def _summary(p, results):
    """Display both checks and the two counts that determine the excess."""
    p.line(2, 122, 452, 122, "ink", .65)
    for left, label in [(2, "Qwen3-8B"), (77, "Control margin"), (159, "Flip margin"),
                        (239, "Sole leads"), (298, "Both lead"), (366, "Excess (pp)")]:
        p.text(left, 130, label, 8.5, style=r"\bfseries")
    p.line(2, 138, 452, 138, "rule", .48)
    for i, (r, ds) in enumerate(zip(results, ["TriviaQA", "PopQA"])):
        if r["model"] != "Qwen3-8B" or r["holm"]["H2"] >= .05:
            raise ValueError("Framework requires two passing controls")
        _, shares = _lead_map(r)
        n = r["n_flip"]
        correct, foil = np.rint(shares[1:3] * n / 100).astype(int)
        y = 146 + i*13.5
        p.text(2, y, f"{ds} ({n})", 8.6)
        p.text(251, y, str(correct), 8.8, "berry", "right", r"\bfseries")
        p.text(260, y, "vs.", 8.1, "muted", "center")
        p.text(269, y, str(foil), 8.8, "sea", style=r"\bfseries")
        a, b, c = r["H2"]["mean"], r["H3"]["mean"], r["H6"]["excess"] * 100
        for left, num, scale, color, label in [
                (77, a, 6, "blue", f"{a:+.2f}"), (159, b, 6, "pink", f"{b:+.2f}"),
                (366, c, 30, "violet", f"{c:+.1f}")]:
            start = left + (33 if left == 366 else 25)
            p.text(start - 5, y, label, 8.4, "ink", "right")
            p.rect(start, y-3, 42, 6, "neutral")
            p.rect(start, y-3, 42 * num/scale, 6, color)
        together = int(round(shares[3] * n / 100))
        p.text(316, y, str(together), 8.8, "ink", "center")
    p.line(2, 167.5, 452, 167.5, "ink", .65)


def plot_overview(path, results=None, popqa=None):
    if results is None or popqa is None:
        report = json.loads(Path("reports/flip_confirm.json").read_text())
        results, popqa = report["results"], report["popqa"]
    refs = [next(r for r in rows if r["model"] == "Qwen3-8B") for rows in [results, popqa]]
    trace = _example(refs[0])
    plate = Plate(225)
    for x in (120, 311):
        plate.line(x, 2, x, 170, "black", .31)
    _candidates(plate)
    _backbone(plate)
    _comparison(plate, trace, refs[0]["mid_layers"])
    # Translate the original graph and compact summary together, preserving all scales.
    plate.commands.append(r"\begin{scope}[shift={(0,56)}]")
    _lens(plate, trace, refs[0]["mid_layers"])
    _summary(plate, refs)
    plate.commands.append(r"\end{scope}")
    plate.save(path, export_source=True)
