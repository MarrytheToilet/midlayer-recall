"""Figures for the flip study. TeX handles all type and vector PDF data layers carry dense marks."""

import json
from io import BytesIO
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde

from .flip_leads import _flip_rows, _lead_map, lead_bands
from .flip_overview import plot_overview
from .flip_typeset import COLORS, Plate, point

BOLD = r"\bfseries"
ITALIC = r"\itshape"
REF = "Qwen3-8B"
EDIT_KEYS = ("mean_center_late_mlp", "prior_0.25", "prior_0.5", "prior_1.0",
             "layer_contrast_0.25", "layer_contrast_0.5", "layer_contrast_1.0")


def lead_profile(result):
    """Only c beats w vs only f beats w. Both/neither cancel in the paired H6 contrast."""
    grid, shares = _lead_map(result)
    by_layer = np.stack([(grid == value).mean(0) for value in (1, 2)])
    return 100 * by_layer, shares[[1, 2]]


def writing_profile(result):
    """Two signed ratios of means, with the embedding included in cumulative attribution."""
    rows = _flip_rows(result)
    final = np.mean([r["final_cw"] for r in rows])
    direct = np.mean([np.add(r["dla_attn_cw"], r["dla_mlp_cw"]) for r in rows], axis=0)
    written = (np.mean([r["dla_embed_cw"] for r in rows]) + np.cumsum(direct)) / final
    readable = np.mean([r["lens_cw"] for r in rows], axis=0) / final
    pre = min(result["late_layers"]) - 1
    np.testing.assert_allclose(written[-1], 1, atol=1e-4)
    np.testing.assert_allclose(written[-1] - written[pre], result["H1"]["late_share"])
    np.testing.assert_allclose(readable[pre], result["readable_before_late"]["lens"])
    return 100 * readable, 100 * written, pre


def recoveries(result):
    """Matched counts for the complete intervention grid, on a common denominator."""
    row = []
    for key in EDIT_KEYS:
        edit = result["H5"][key]
        gain, loss = edit["flip_gained"], edit["control_lost"]
        if edit["net"] != gain - loss or loss <= 0 or gain < 0:
            raise ValueError(f"Revisit recovery scale for {result['model']} / {key}")
        row.append(100 * gain / loss)
    return row


def matched_indices(archive, result):
    """Map archived token IDs to candidate rows. The foil is the protocol foil, not any error."""
    meta = archive["test_meta"]
    axes = {q: (c, f) for q, c, _, f in archive["axes_meta"]}
    ix = {(q, i): j for j, (q, i, _) in enumerate(meta)}
    if len(ix) != len(meta) or len(axes) != result["n_control"] + result["n_flip"]:
        raise ValueError("Archived candidates do not match the confirmatory questions")
    pairs = []
    q = 0
    for split in result["split"].split(","):
        with (Path(result["run"]) / f"pools_{split}.jsonl").open() as src:
            for line in src:
                if q in axes:
                    cands = json.loads(line)["candidates"]
                    token_rows = {}
                    for j, cand in enumerate(cands):
                        if (q, j) in ix:
                            token = cand["answer_token_ids"][0]
                            if token in token_rows:
                                raise ValueError("Candidate first token is ambiguous")
                            token_rows[token] = ix[q, j]
                    pairs.append([token_rows[token] for token in axes[q]])
                q += 1
    pairs = np.array(pairs)
    if len(pairs) != len(axes) or not (meta[pairs, 2] == [1, 0]).all():
        raise ValueError("Correct/foil labels disagree with test candidate metadata")
    return pairs


def training_plane(train, labels):
    """One shared plane per layer, trained across both positions in the archived PCA basis."""
    states = train.reshape(-1, train.shape[-1]).astype(float)
    y = np.repeat(labels, 2)
    center = states.mean(0)
    states -= center
    direction = states[y == 1].mean(0) - states[y == 0].mean(0)
    direction /= np.linalg.norm(direction)
    # The second axis is the highest-variance direction perpendicular to the first.
    residual = states - np.outer(states @ direction, direction)
    pc = np.linalg.eigh(residual.T @ residual)[1][:, -1]
    pc *= np.sign(pc[np.argmax(np.abs(pc))])
    basis = np.column_stack((direction, pc))
    return center, basis / (states @ basis).std(0)


def hidden_summary(path, result, depths):
    with np.load(path) as z:
        layers = z["layers"] + 1
        if z["model"].item() != result["model"] or not np.array_equal(
                layers, np.rint(np.array(depths) * result["n_layers"])):
            raise ValueError(f"Model or depth mismatch in {path}")
        train, labels = z["train_coords"], z["train_meta"][:, 2]
        test = z["test_coords"][matched_indices(z, result)].astype(float)
    rates = []
    planes = []
    for k in range(len(layers)):
        origin, basis = training_plane(train[:, :, k], labels)
        xy = (test[:, :, :, k] - origin) @ basis
        planes.append(xy)
        delta = xy[:, 0, :, 0] - xy[:, 1, :, 0]
        rates.append(100 * ((delta > 0) + .5 * (delta == 0)).mean(axis=0))
    return layers, np.array(rates), planes


def render_figures(results, popqa, state_paths, out):
    """A partial report can still build the panels for which it supplies complete inputs."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = {r["model"] for r in results}
    if REF in names:
        plot_overview(out / "flip_overview.pdf", results)
        if any(r["model"] == REF for r in popqa):
            plot_leads(results, popqa, out / "flip_leads.pdf")
    if REF in names and names <= state_paths.keys():
        config = Path(__file__).resolve().parents[2] / "configs/flip_supp_protocol_20261203.json"
        depths = json.loads(config.read_text())["probe"]["layer_depths"]
        plot_hidden(results, state_paths, depths, out / "flip_hidden.pdf")


def _data_layer(width, height):
    fig = Figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return ax


def _as_pdf(ax):
    stream = BytesIO()
    ax.figure.savefig(stream, format="pdf", transparent=True, metadata={"CreationDate": None})
    ax.figure.clear()
    return stream.getvalue()


def _hex(name):
    return "#" + COLORS[name]


def _bar(plate, start, y, length, fill, stroke, height=7):
    plate.rect(start, y - height / 2, length, height, fill)
    plate.line(start + length, y - height / 2, start + length, y + height / 2, stroke, .8)


def _signed(value):
    return ("$-$" if value < 0 else "+") + f"{abs(value):.1f}"


def lead_curves(result):
    """Inclusive lead rates at each block and the separately scored band means."""
    grid, shares = _lead_map(result)
    curves = np.array([(grid & bit != 0).mean(0) for bit in (1, 2)]) * 100
    mid = shares[[1, 2]] + shares[3]
    np.testing.assert_allclose(mid, [100 * result["H6"][key]
                                    for key in ("p_correct_ahead", "p_foil_ahead")])
    return curves, mid


BANDS = {1: ("Correct only", "rose!66!white", "berry"), 3: ("Both", "violet!78!white", "plum"),
         2: ("Foil only", "sky!62!white", "sea"), 0: ("Neither", "neutral", "muted")}


def _runs(row):
    """Yield (start, stop, value) for each run of equal codes along one question."""
    edges = np.flatnonzero(np.diff(row)) + 1
    for start, stop in zip(np.r_[0, edges], np.r_[edges, len(row)]):
        yield start, stop, row[start]


def _spread(centers, gap):
    """Push label positions down to a minimum spacing while keeping their order."""
    out = list(centers)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i-1] + gap)
    return out


def plot_leads(results, popqa, path):
    """One row per flip and one column per block. Band heights are the mid-band outcome shares."""
    p = Plate(207, width=219)
    for x, code in zip([1, 63, 99, 151], (1, 3, 2, 0)):
        label, fill, _ = BANDS[code]
        p.rect(x, 3.9, 8, 6.2, fill)
        p.text(x + 10.5, 7, label, 8)
    left, cell, height, gap = 24, 4.5, 62, 1.3
    right = left + 36 * cell
    for i, (label, rows) in enumerate([("TriviaQA", results), ("PopQA", popqa)]):
        r = next(v for v in rows if v["model"] == REF)
        if r["holm"]["H2"] >= .05 or list(r["mid_layers"]) != list(range(14, 25)):
            raise ValueError("The map needs a passing control and blocks 15–25")
        bands = lead_bands(r)
        n = sum(len(g) for _, g in bands)
        if n != r["n_flip"] or any(g.shape[1] != 36 for _, g in bands):
            raise ValueError("Unexpected flip or block count")
        top = 30 + 84 * i
        p.text(1, top - 8, label, 9.8, style=BOLD)
        p.text(right, top - 8, f"{n} flips", 8, "muted", "right")
        p.text(right + 25, top - 8, r"\%", 7.8, "muted", "right")
        p.commands.append(rf"\node[rotate=90,text=muted,font=\fontsize{{7.8bp}}{{8.6bp}}\selectfont] "
                          rf"at (11,{top + height / 2:.2f}) {{one flip per row}};")
        unit = (height - gap * 3) / n
        y = top
        centers = []
        for code, grid in bands:
            span = unit * len(grid)
            p.rect(left, y, right - left, span, "neutral!70!white")
            for k, row in enumerate(grid):
                for start, stop, value in _runs(row):
                    if value:
                        fill = BANDS[value][1]
                        p.commands.append(
                            rf"\path[fill={fill}] {point(left + start*cell, y + k*unit - .03)} "
                            rf"rectangle {point(left + stop*cell, y + (k+1)*unit + .03)};")
            centers.append(y + span / 2)
            y += span + gap
        for mark in (14, 25):
            p.line(left + mark*cell, top - 2.2, left + mark*cell, top + height + 2.2, "ink", .55,
                   "dash pattern=on 1.6bp off 1.2bp")
        p.line(left + 14*cell, top - 2.2, left + 25*cell, top - 2.2, "ink", .55)
        for (code, grid), yy in zip(bands, _spread(centers, 8.4)):
            p.text(right + 25, yy, f"{100 * len(grid) / n:.1f}", 8.1, BANDS[code][2], "right", BOLD)
            p.line(right + 1.5, yy, right + 5, yy, BANDS[code][2], .7)
        for k in [1, 8, 15, 25, 30, 36]:
            x = left + (k - .5) * cell
            p.line(x, top + height + .6, x, top + height + 3, "rule", .5)
            if i:
                p.text(x, top + height + 9, str(k), 8, "muted", "center")
    p.text((left + right) / 2, 200.5, "Transformer block", 8.7, "ink", "center")
    p.save(path, export_source=True)


def _excess_rows(results, popqa):
    return [(ds, r["model"].removesuffix("-Instruct"), r["H6"]["excess"] * 100)
            for ds, rows in [("TriviaQA", results), ("PopQA", popqa)]
            for r in rows if r["holm"].get("H2", 1) < .05]


def _writing_panel(p, results):
    """Read both models at the protocol cutoff immediately preceding the late band."""
    p.title(2, "a", "Margin before the late band")
    p.key(2, 23, "Lens", "blue", "sea")
    p.key(49, 23, "Cumulative DLA", "pink", "berry")
    for tick in [0, 25, 50, 75, 100]:
        y = 122 - .85*tick
        p.line(25, y, 150, y, "grid" if tick else "rule")
        p.text(20, y, str(tick) + (r"\%" if tick == 100 else ""), 8, "muted", "right")
    for j, model in enumerate(["Qwen3-4B", REF]):
        lens, direct, pre = writing_profile(next(r for r in results if r["model"] == model))
        if pre != 29:
            raise ValueError("Expected block 30 before the late band")
        center = 57 + 62*j
        for dx, values, fill, edge in [(-10, lens, "blue", "sea"), (10, direct, "pink", "berry")]:
            val = values[pre]
            if not 0 <= val <= 89:
                raise ValueError("Pre-late fraction would be clipped")
            top = 122 - .85*val
            p.rect(center+dx-8.5, top, 17, .85*val, fill)
            p.line(center+dx-8.5, top, center+dx+8.5, top, edge, .95)
            p.rect(center+dx-9.2, top-11.5, 18.4, 10.55, "white")
            p.text(center+dx, top-6.3, rf"{val:.0f}\%", 8.3, edge, "center", BOLD)
        p.text(center, 134, model, 8.3, align="center")


def pooled_edits(results):
    """One unit is a model–question pair. Sum the counts before computing the recovery ratio."""
    for r in results:
        recoveries(r)
    rows = []
    for key in EDIT_KEYS:
        gain, loss = (sum(r["H5"][key][metric] for r in results)
                      for metric in ["flip_gained", "control_lost"])
        rows.append((gain, loss, 100 * gain / loss))
    return rows


def plot_edits(results, path):
    p = Plate(143)
    _writing_panel(p, results)
    p.title(167, "b", "How many answers does each edit recover?")
    for x, txt, anchor in [(167, "Edit", "left"), (249, "Gained", "right"), (283, "Lost", "right"),
                           (318, "Net", "right"), (333, "Gains per 100 losses", "left")]:
        p.text(x, 23, txt, 8.3, align=anchor, style=BOLD)
    p.line(167, 30, 452, 30)
    labels = ["MLP mean", "Prior .25", "Prior .50", "Prior 1", "Contrast .25", "Contrast .50", "Contrast 1"]
    for i, (label, (g, loss, v)) in enumerate(zip(labels, pooled_edits(results))):
        y = 39 + 13.8*i + (i >= 1)*3.5 + (i >= 4)*3.5
        if i in (1, 4):
            p.line(167, y - 8.7, 452, y - 8.7, "grid")
        p.text(167, y, label, 8.4)
        for x, value in [(249, g), (283, loss), (318, g-loss)]:
            p.text(x, y, ("$-$" if value < 0 else "") + f"{abs(value):,}", 8.3, align="right")
        if not 0 <= v < 100:
            raise ValueError("Check break-even scale")
        p.rect(333, y-3.65, 90, 7.3, "neutral")
        _bar(p, 333, y, .9*v, "blue", "sea", 7.3)
        p.text(452, y, f"{v:.1f}", 8.3, align="right")
    p.line(167, 138, 452, 138, "ink", .6)
    p.save(path)


def paired_coordinates(xy, pos):
    """Foil and correct positions of each held-out pair on the correctness direction."""
    return xy[:, 1, pos, 0], xy[:, 0, pos, 0]


def _pairs(foil, correct, size, lo, hi):
    ax = _data_layer(size, size)
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ahead = correct > foil
    order = np.random.default_rng(20261203).permutation(len(foil))
    palette = np.where(ahead, _hex("rose"), _hex("sky"))
    ax.scatter(foil[order], correct[order], s=3.6, c=palette[order], alpha=.62, edgecolors="none")
    u, v = np.mgrid[lo:hi:150j, lo:hi:150j]
    z = gaussian_kde(np.vstack([foil, correct]))(np.vstack([u.ravel(), v.ravel()])).reshape(u.shape)
    density = np.sort(z.ravel())[::-1]
    level = density[np.searchsorted(density.cumsum(), .5 * density.sum())]
    ax.contour(u, v, z, levels=[level], colors=[_hex("ink")], linewidths=.85)
    return _as_pdf(ax)


def _pair_panel(p, x, xy, pos, share, lo, hi):
    """Each question is one point. Above the diagonal the correct answer lies farther along."""
    size, y = 116, 30
    p.title(x, "ab"[pos], "First answer token" if pos == 0 else "Last answer token")
    corners = [point(x, y), point(x + size, y), point(x + size, y + size), point(x, y + size)]
    p.commands.append(rf"\path[fill=blush!62!white] {corners[3]} -- {corners[0]} -- {corners[1]} -- cycle;")
    p.commands.append(rf"\path[fill=ice!70!white] {corners[3]} -- {corners[2]} -- {corners[1]} -- cycle;")
    for k in range(int(np.floor(lo / 2)) * 2 + 2, int(np.ceil(hi)), 2):
        t = (k - lo) / (hi - lo)
        p.line(x + size*t, y, x + size*t, y + size, "white", .6)
        p.line(x, y + size*(1-t), x + size, y + size*(1-t), "white", .6)
        p.text(x + size*t, y + size + 7, str(k).replace("-", "$-$"), 8, "muted", "center")
        if not pos:
            p.text(x - 3, y + size*(1-t), str(k).replace("-", "$-$"), 8, "muted", "right")
    foil, correct = paired_coordinates(xy, pos)
    p.graphic(x, y, size, size, f"pairs{pos}", _pairs(foil, correct, size, lo, hi))
    p.line(x, y + size, x + size, y, "ink", .6, "dash pattern=on 2.4bp off 1.6bp")
    backing = "fill opacity=.84,rounded corners=1.6bp"
    p.rect(x + 3, y + 3, 46, 21.5, "white", extra=backing)
    p.text(x + 6, y + 9.5, rf"{share:.1f}\%", 10, "berry", style=BOLD)
    p.text(x + 6, y + 19, "correct ahead", 7.4, "muted")
    p.rect(x + size - 43, y + size - 24.5, 40, 21.5, "white", extra=backing)
    p.text(x + size - 6, y + size - 18, rf"{100 - share:.1f}\%", 10, "sea", "right", BOLD)
    p.text(x + size - 6, y + size - 8.5, "foil ahead", 7.4, "muted", "right")


def _depth_means(rates):
    if rates.ndim != 3 or rates.shape[-1] != 2 or not np.isfinite(rates).all():
        raise ValueError("Invalid hidden-state summary")
    if rates.min() < 0 or rates.max() > 100:
        raise ValueError("Invalid percentage in hidden-state summary")
    return rates.mean(0)


def paired_gaps(planes):
    """Correct minus foil along the correctness direction, per depth, pair and position."""
    return [xy[:, 0, :, 0] - xy[:, 1, :, 0] for xy in planes]


def gap_densities(gaps_by_model, grid):
    """Average each depth's kernel density over models so that every model counts equally."""
    out = np.zeros((len(gaps_by_model[0]), 2, len(grid)))
    for gaps in gaps_by_model:
        for k, gap in enumerate(gaps):
            for pos in range(2):
                out[k, pos] += gaussian_kde(gap[:, pos])(grid)
    return out / len(gaps_by_model)


def _ridges(p, rates, gaps_by_model, depths):
    p.title(299, "c", "Paired gap across depth")
    means = _depth_means(rates)
    if len(depths) != len(means):
        raise ValueError("Depths and rates do not align")
    lo, hi, left, right = -3, 5, 327, 411
    grid = np.linspace(lo, hi, 121)
    density = gap_densities(gaps_by_model, grid)
    xs = left + (grid - lo) / (hi - lo) * (right - left)
    scale = 25 / density.max()
    zero = left + (0 - lo) / (hi - lo) * (right - left)
    p.text(322, 22, "Depth", 7.8, "muted", "right")
    p.text(432, 22, "First", 7.8, "sea", "right", BOLD)
    p.text(453, 22, "Last", 7.8, "berry", "right", BOLD)
    p.line(zero, 27, zero, 146, "rule", .55)
    for i, (depth, (first, last)) in enumerate(zip(depths, means)):
        base = 47 + i * 16.5
        p.line(left, base, right, base, "grid", .45)
        for pos, fill, edge in [(0, "blue", "sea"), (1, "pink", "berry")]:
            ys = base - scale * density[i, pos]
            outline = " -- ".join(point(a, b) for a, b in zip(xs, ys))
            p.commands.append(rf"\path[fill={fill},fill opacity=.74] {point(xs[0], base)} -- {outline} "
                              rf"-- {point(xs[-1], base)} -- cycle;")
            p.commands.append(rf"\draw[draw={edge},line width=.7bp] {outline};")
        p.text(322, base - 4, rf"{100*depth:g}\%", 7.9, "muted", "right")
        p.text(432, base - 4, f"{first:.0f}", 8.1, "sea", "right")
        p.text(453, base - 4, f"{last:.0f}", 8.1, "berry", "right")
    for k in range(-2, 5, 2):
        x = left + (k - lo) / (hi - lo) * (right - left)
        p.text(x, 153, str(k).replace("-", "$-$"), 8, "muted", "center")
    p.text((left + right) / 2, 163, r"Correct $-$ foil (SD)", 8.4, align="center")


def plot_hidden(results, state_paths, depths, path):
    summaries = {r["model"]: hidden_summary(state_paths[r["model"]], r, depths) for r in results}
    layers, rates, planes = summaries[REF]
    mid = next(r["mid_layers"] for r in results if r["model"] == REF)
    idx = max(k for k, layer in enumerate(layers) if layer - 1 in mid)
    xy = planes[idx]
    values = xy[..., 0]
    lo, hi = np.floor(values.min() - .1), np.ceil(values.max() + .1)
    p = Plate(168)
    for pos, x in enumerate([27, 159]):
        _pair_panel(p, x, xy, pos, rates[idx, pos], lo, hi)
    p.text(27, 22, f"{REF}   /   block {layers[idx]}   /   {len(xy):,} pairs", 8.1, "muted")
    p.text(159, 22, "Above the diagonal, correct leads", 8.1, "muted")
    p.commands.append(r"\node[rotate=90,text=ink,font=\fontsize{8.4bp}{9bp}\selectfont] "
                      r"at (5,88) {Correct answer (SD)};")
    p.text(151, 163, "Foil on the correctness direction (SD)", 8.5, align="center")
    _ridges(p, np.stack([s[1] for s in summaries.values()]),
            [paired_gaps(s[2]) for s in summaries.values()], depths)
    p.save(path)


def plot_regimes(results, popqa, path):
    """Retain control failures explicitly. Only interpretable cells have H3 and H6 marks."""
    p = Plate(168, width=219)
    p.text(1, 6, "Model", 8.4, style=BOLD)
    p.text(68, 6, "H2", 8.4, align="center", style=BOLD)
    p.text(120, 6, r"Flip / $\delta$", 8.4, align="center", style=BOLD)
    p.text(187, 6, "H6 (pp)", 8.4, align="center", style=BOLD)
    p.line(1, 13, 218, 13, "ink", .6)
    for ds, top, rows in [("TriviaQA", 21, results), ("PopQA", 96, popqa)]:
        p.text(1, top, ds, 8.4, style=BOLD)
        p.line(45, top, 218, top, "grid")
        for i, r in enumerate(rows):
            y = top + 13 + i * 12
            passed = r["holm"]["H2"] < .05
            p.text(1, y, r["model"].removesuffix("-Instruct"), 7.9)
            p.text(78, y, _signed(r["H2"]["mean"]), 8.1, "ink" if passed else "muted", "right")
            if not passed:
                p.text(150, y, "Lens control failed", 7.9, "muted", "center", ITALIC)
                continue
            for x, val, cutoff, scale, label in [
                    (95, r["H3"]["mean"] / r["H3"]["margin"], 1, 21, 147),
                    (163, r["H6"]["excess"] * 100, 10, 1.24, 218)]:
                p.rect(x, y - 3.4, 33, 6.8, "pale")
                p.line(x, y - 3.4, x, y + 3.4, "grey", .4)
                fill, edge = ("pink", "berry") if val > cutoff else ("blue", "sea")
                _bar(p, x, y, val*scale, fill, edge, 6.4)
                p.line(x + cutoff*scale, y - 4.4, x + cutoff*scale, y + 4.4, "ink", .55)
                txt = f"{val:.2f}".replace("-", "$-$") if cutoff == 1 else _signed(val)
                p.text(label, y, txt, 7.65, align="right")
    p.line(1, 165, 218, 165, "ink", .6)
    p.save(path)
