"""A paired lead test on one archived question, from token selection to scoring."""

import json
from pathlib import Path

import numpy as np

from .flip_typeset import Plate, point

BOLD = r"\bfseries"
EXAMPLE = "sfq_17203"
QUESTION = "Chang Beer originates from which country?"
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
    if trace["group"] != "flip" or pool["question"] != QUESTION:
        raise ValueError("Unexpected framework example")
    for role, (parts, ids) in TOKENS.items():
        cand = next(c for c in pool["candidates"] if c["answer_token_ids"] == ids)
        greedy = any(s["kind"] == "greedy" for s in cand["sources"])
        if (cand["text"] != "".join(parts) or trace[role] != ids[0]
                or bool(cand["em"]) != (role == "correct") or greedy != (role == "winner")):
            raise ValueError(f"Stale tokenization for {role}")
    return trace


def _dot(p, x, y, radius, fill, stroke="none", width=.5):
    p.commands.append(rf"\path[draw={stroke},fill={fill},line width={width}bp] "
                      rf"{point(x, y)} circle[radius={radius}bp];")


def _stage(p, x, y, letter, title):
    _dot(p, x + 6, y, 6, "ink")
    p.text(x + 6, y - .45, letter, 10.1, "white", "center", BOLD)
    p.text(x + 16, y, title, 10.6, style=BOLD)


def _question(p):
    """The same prompt branches to candidate generation and the uncued readout."""
    p.rect(2, 18, 174, 23, "ice!38", "sky!62", .55, "rounded corners=4bp")
    # Globe and location pin for the country-of-origin question.
    _dot(p, 13, 30, 6.4, "ice", "sea", .55)
    p.commands.append(r"\draw[draw=sea,line width=.45bp] (13,30) ellipse (3bp and 6.4bp);")
    for y, half in [(27, 5.6), (30, 6.2), (33, 5.6)]:
        p.line(13 - half, y, 13 + half, y, "sea", .4)
    p.commands.append(r"\path[fill=rose,draw=white,line width=.55bp] (17.5,31) "
                      r".. controls (16,29) and (13.7,27) .. (13.7,25) "
                      r".. controls (13.7,20) and (21.3,20) .. (21.3,25) "
                      r".. controls (21.3,27) and (19,29) .. cycle;")
    _dot(p, 17.5, 25, 1.4, "white")
    p.text(98, 29.5, QUESTION, 8.35, align="center", style=r"\itshape")
    p.line(26, 41, 26, 54, "muted", .75, "->")


def _stack(p, x, y):
    """An exploded transformer stack with a snowflake marking frozen weights."""
    for i in range(6):
        middle = i in (2, 3)
        face, top, side = ("violet", "lilac", "plum!68") if middle else ("blue", "ice", "sky!86")
        p.commands.append(rf"\begin{{scope}}[shift={{{point(x, y - 7.5 * i)}}}]")
        p.commands.append(rf"\path[fill={face},draw=muted,line width=.45bp] "
                          r"(0,0) rectangle (30,4.5);")
        p.commands.append(rf"\path[fill={side},draw=muted,line width=.45bp] "
                          r"(30,0) -- (37,-5) -- (37,-.5) -- (30,4.5) -- cycle;")
        p.commands.append(rf"\path[fill={top},draw=muted,line width=.45bp] "
                          r"(0,0) -- (7,-5) -- (37,-5) -- (30,0) -- cycle;")
        for k in range(1, 6):
            p.line(5 * k, 0, 5 * k, 4.5, "white", .48)
            p.line(5 * k, 0, 5 * k + 7, -5, "white", .5)
        p.commands.append(r"\end{scope}")
    _dot(p, x + 16, y - 16.3, 10.8, "white")
    _dot(p, x + 16, y - 16.3, 9.5, "sea")
    for angle in range(0, 360, 60):
        p.commands.append(rf"\begin{{scope}}[shift={{{point(x + 16, y - 16.3)}}},rotate={angle}]")
        p.line(0, 0, 0, 7, "white", .85, "line cap=round")
        p.route([(-1.9, 6.3), (0, 4.5), (1.9, 6.3)], "white", .8, "line cap=round")
        p.commands.append(r"\end{scope}")


def _branch_rules(p):
    """Show the two steps that determine the pool and the foil."""
    for j, y in enumerate([128, 132, 136]):
        p.route([(4, 132), (7, 132), (10, y), (13, y)], "muted", .7)
        _dot(p, 13, y, 1.25, ["rose", "muted", "sky"][j])
        p.rect(3, 141 + 3.1 * j, 11 - 3 * j, 2, ["sea", "sky", "blue"][j])
    _dot(p, 4, 132, 1.65, "ink")
    p.text(20, 132, "Top token per letter or digit (A–Z, 0–9)", 8.6, "muted")
    p.text(20, 145, "Rank by mean log probability", 8.6, "muted")


def _candidates(p):
    """Only the token identities carry over from the generated branches."""
    _stage(p, 2, 7, "a", "Find a foil for the same question")
    _question(p)
    _stack(p, 7.5, 98.5)
    p.text(26, 113, "Qwen3-8B", 8.8, align="center", style=BOLD)
    for y in (69.5, 96.5):
        p.commands.append(rf"\draw[draw=rule,line width=.6bp,dashed] (45,83) "
                          rf".. controls (53,83) and (52,{y}) .. (60,{y});")
        for x in (62, 65, 68):
            _dot(p, x, y, .75, "grey")
    for y, role, label, symbol, fill, edge, dark, width in [
            (56, "correct", "Correct", "$c$", "pink", "rose", "berry", 21),
            (83, "winner", "Greedy", "$w$", "neutral", "grey", "ink", 46),
            (110, "foil", "Foil", "$f$", "blue", "sky", "sea", 25)]:
        p.commands.append(rf"\draw[draw={edge},line width=1bp] (45,83) "
                          rf".. controls (56,83) and (50,{y}) .. (63,{y});")
        _dot(p, 65, y, 6.4, "white", edge, .7)
        words = TOKENS[role][0]
        p.text(65, y, words[0][0], 8.1, dark, "center", BOLD)
        p.line(72, y, 80, y, edge, .8, "->")
        if len(words) > 1:
            p.rect(81, y - 7.7, 46, 15.4, "white", edge, .6, "rounded corners=2bp")
        p.rect(81, y - 7.7, width, 15.4, fill, edge, .6, "rounded corners=2bp")
        p.text(81 + width / 2, y, words[0], 9.7, dark, "center", BOLD)
        if len(words) > 1:
            p.text(104 + width / 2, y, words[1], 9.1, "ink", "center")
        _dot(p, 136.5, y, 5.7, fill, edge)
        p.text(136.5, y, symbol, 9.4, dark, "center")
        p.text(145, y, label, 8.6, dark)
    _branch_rules(p)


def _residual(p, x, width, name):
    """One sublayer and its residual connection."""
    plus = x + width + 14
    p.rect(x + 5, 24, width, 19, "ice!65", "sky", .55, "rounded corners=2bp")
    p.text(x + 5 + width / 2, 50, name, 8.4, "muted", "center")
    p.route([(x, 33.5), (x, 18.5), (plus, 18.5), (plus, 29.5)],
            "muted", .65, "rounded corners=2bp,->")
    p.line(x, 33.5, x + 5, 33.5, "muted", .65)
    p.line(x + 5 + width, 33.5, plus - 3.6, 33.5, "muted", .65, "->")
    _dot(p, plus, 33.5, 3.5, "white", "muted", .65)
    p.line(plus - 2, 33.5, plus + 2, 33.5, "ink", .6)
    p.line(plus, 31.5, plus, 35.5, "ink", .6)


def _block(p):
    # Schematic causal connectivity, not a heatmap of measured weights.
    _residual(p, 246, 32, "Attention")
    for row in range(5):
        for col in range(5):
            p.rect(256 + 4.6 * col, 26 + 3.1 * row, 4, 2.55,
                   "sky!95!sea" if col <= row else "white", "sky!40", .25)
    p.line(295.5, 33.5, 300, 33.5, "muted", .65, "->")
    _residual(p, 300, 34, "MLP")
    layers = [[(309, 29), (309, 38)], [(322, v) for v in (27.5, 33.5, 39.5)],
              [(335, 29), (335, 38)]]
    for left, right in zip(layers, layers[1:]):
        for a in left:
            for b in right:
                p.route([a, b], "sea!75", .4)
    for column, fill in zip(layers, ["blue", "pink", "blue"]):
        for x, y in column:
            _dot(p, x, y, 1.8, fill, "muted", .42)


def _project(p):
    """Read a state through the ridge map and the frozen output matrix."""
    p.rect(361, 16.5, 90, 27, "lilac!45", "violet", .5, "rounded corners=3bp")
    for x, label in [(373, "Norm"), (395, r"$A_\ell$"), (418, r"$W_U$"), (441, r"$z_\ell$")]:
        p.text(x, 38.6, label, 8.3, align="center")
    for x in [379, 403, 426]:
        p.line(x, 25.5, x + 7.2, 25.5, "plum", .65, "->")
    norms = ["plum!40", "plum!75", "plum!38", "plum!95", "plum!55"]
    rows = ["pink", "grid", "grey!80", "grid", "blue"]
    logits = ["rose", "grid", "muted", "grid", "sky"]
    for j in range(5):
        p.rect(370, 18.65 + 3 * j, 6, 2.5, norms[j])
        p.rect(438, 18.65 + 3 * j, 6, 2.5, logits[j])
        for k in range(5):
            p.rect(388 + k * 2.95, 18.65 + j * 3, 2.5, 2.5, "plum!55")
            p.rect(411 + k * 2.95, 18.65 + j * 3, 2.5, 2.5, rows[j])
    p.text(406, 51, "Fitted lens", 8.5, "plum", "center", BOLD)


def _readout(p):
    _stage(p, 192, 7, "b", "Trace the tokens before generation")
    p.text(451, 7, r"At each block $\ell$", 8.4, "muted", "right")
    p.line(176, 29.5, 186, 29.5, "muted", .8, "->")
    for i in range(5):
        active = i == 4
        x = 188 + 8.5 * i
        p.rect(x, 22, 6.2, 16, "lilac" if active else "pale",
               "plum" if active else "rule", .55, "rounded corners=1bp")
        for j, shade in enumerate([45, 90, 65, 30]):
            color = f"plum!{shade}" if active else f"rule!{shade / 2}"
            p.rect(x + 1, 23 + j * 3.6, 4.2, 3, color)
    p.line(229, 33.5, 246, 33.5, "muted", .65, "->")
    p.text(211.5, 50, "Last prompt position", 8.05, "muted", "center")
    _block(p)
    p.line(351.5, 33.5, 360, 33.5, "muted", .65, "->")
    _project(p)


def _lens(p, correct, foil, mid):
    """One plotted point per block, with the averaging interval aligned to the block strip."""
    p.text(192, 67, "Margin over China (logits)", 8.7, style=BOLD)

    def marker(x, y, stroke):
        if stroke == "berry":
            _dot(p, x, y, 1.45, "white", stroke, .85)
        else:
            p.rect(x - 1.35, y - 1.35, 2.7, 2.7, "white", stroke, .85)

    for start, title, ink, dash in [(348, "Th", "berry", ""), (404, "Viet", "sea", "dashed")]:
        p.line(start, 67, start + 17, 67, ink, 1.35, dash)
        marker(start + 8.5, 67, ink)
        p.text(start + 21, 67, title, 8.9, ink, style=BOLD)
    x = np.linspace(209, 447, 36)
    half = (x[1] - x[0]) / 2

    def y(value):
        return 92 - 2.55 * value

    start, end = x[mid[0]] - half, x[mid[-1]] + half
    p.rect(start, y(6), end - start, y(-16) - y(6), "lilac!83")
    for bound in (start, end):
        p.line(bound, y(6), bound, y(-16), "violet", .65, "dashed")
    for v in (5, 0, -5, -10, -15):
        p.line(x[0] - half, y(v), x[-1] + half, y(v), "grey" if v == 0 else "grid",
               .75 if v == 0 else .38)
        p.text(x[0] - 6, y(v), ("$-$" if v < 0 else "") + str(abs(v)), 8.1, "muted", "right")
    for values, stroke, extra in [(correct, "berry", ""), (foil, "sea", "dash pattern=on 3.6bp off 1.6bp")]:
        if len(values) != len(x) or not np.all((-16 <= values) & (values <= 6)):
            raise ValueError("Unexpected layer range for the framework example")
        p.route(zip(x, y(values)), stroke, 1.25, extra)
        for k in mid:
            marker(x[k], y(values[k]), stroke)
    # Only place the bracket in empty plot space, below the two trajectories.
    if min(correct[:mid[-1] + 1].min(), foil[:mid[-1] + 1].min()) > -10:
        p.route([(start + 2, 120), (start + 2, 124), (end - 2, 124), (end - 2, 120)],
                "plum", .55, "rounded corners=1.5bp")
        p.line(298, 124, 288, 124, "plum", .65, "->")
        p.text(284, 124, r"Mean margin $m(t,w)$", 8.2, "plum", "right")
    for k, xy in enumerate(x):
        p.rect(xy - half + .55, 135, 2 * half - 1.1, 3.8,
               "violet" if k in mid else "neutral", "plum" if k in mid else "rule", .3)
    for k in [1, 8, 15, 25, 30, 36]:
        p.text(x[k - 1], 145.5, str(k), 8, "plum" if k in [15, 25] else "muted", "center")
    p.text((start + end) / 2, 145.5, "Middle layers", 8.2, "plum", "center", BOLD)


def _outcomes(p, correct, foil):
    """Show the signed margins that enter each mean and the four possible outcomes."""
    correct_mean, foil_mean = correct.mean(), foil.mean()
    correct_leads, foil_leads = correct_mean > 0, foil_mean > 0
    p.line(2, 156, 452, 156, "rule", .65)
    _stage(p, 2, 168, "c", "Score the paired leads")
    p.text(2, 182.5, "Average over blocks 15–25", 8.8, "muted")
    # Plot the same eleven signed margins as panel b on a common scale.
    high = max(correct.max(), foil.max(), 0)
    low = min(correct.min(), foil.min(), 0)
    scale = 13 / max(high - low, 1)
    for y, token, values, mean, ink, fill in [
            (198, "Th", correct, correct_mean, "berry", "rose"),
            (216, "Viet", foil, foil_mean, "sea", "sky")]:
        zero = y - 6.5 + high * scale
        for j, v in enumerate(values):
            p.rect(2.5 + 2.6 * j, min(zero, zero - v * scale), 2, abs(v) * scale, fill)
        p.line(2, zero, 31, zero, "muted", .4)
        p.line(33.5, y, 40, y, "muted", .6, "->")
        p.text(42, y, token, 9.2, ink, style=BOLD)
        p.text(65, y, {1: "$>$", 0: "$=$", -1: "$<$"}[np.sign(mean)], 9, align="center")
        p.text(72, y, "China", 9)
    score = int(correct_leads) - int(foil_leads)
    p.route([(96, 198), (100, 198), (100, 216), (96, 216)], "muted", .6, "rounded corners=1.5bp")
    p.line(100, 207, 106, 207, "muted", .65, "->")
    result = {0: "0", 1: "+1", -1: "-1"}
    p.text(109, 207, f"$d_i={result[score]}$", 9.4)
    outcomes = [(True, False, "Correct only"), (False, True, "Foil only"),
                (True, True, "Both lead"), (False, False, "Neither leads")]
    for i, (c, f, label) in enumerate(outcomes):
        x = 182 + i * 78
        active = (correct_leads, foil_leads) == (c, f)
        if active:
            p.rect(x - 36, 161, 72, 63, "blush!40", "rose!76", .65, "rounded corners=4bp")
        elif i and outcomes[i - 1][:2] != (correct_leads, foil_leads):
            p.line(x - 39, 165, x - 39, 220, "grid", .5)
        p.text(x, 169, label, 8.8, "berry" if active else "ink", "center", BOLD)
        p.line(x - 23, 192, x + 30, 192, "grey", .65, "dash pattern=on 3bp off 2bp")
        _dot(p, x - 27.5, 192, 5.3, "neutral", "grey", .5)
        p.text(x - 27.5, 192, "$w$", 8.3, "ink", "center")
        for j, (leads, tok, fill, edge, ink) in enumerate([
                (c, "$c$", "pink", "rose", "berry"), (f, "$f$", "blue", "sky", "sea")]):
            u, v = x + j * 25 - 12, 192 + (-9 if leads else 9)
            _dot(p, u, v, 6.2, fill, edge)
            p.text(u, v, tok, 9.4, ink, "center")
            p.line(u + 9, 192, u + 9, v, edge, .9, "->")
        equation = (rf"$\textcolor{{berry}}{{{int(c)}}}-\textcolor{{sea}}{{{int(f)}}}"
                    rf"={result[int(c) - int(f)]}$")
        p.text(x, 215.3, equation, 9.3, align="center")


def plot_overview(path, results=None, popqa=None):
    """Render one TriviaQA example. The optional PopQA argument is kept for older callers."""
    if results is None:
        results = json.loads(Path("reports/flip_confirm.json").read_text())["results"]
    ref = next(row for row in results if row["model"] == "Qwen3-8B")
    trace, mid = _example(ref), ref["mid_layers"]
    if list(mid) != list(range(14, 25)):
        raise ValueError("Unexpected middle blocks for the reference model")
    # The archive stores winner minus foil. Both curves here use the winner as zero.
    correct, foil = np.asarray(trace["lens_cw"]), -np.asarray(trace["lens_wf"])
    plate = Plate(225)
    _candidates(plate)
    _readout(plate)
    _lens(plate, correct, foil, mid)
    _outcomes(plate, correct[mid], foil[mid])
    plate.save(path, export_source=True)
