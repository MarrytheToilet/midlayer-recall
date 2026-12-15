"""Layered decomposition of final-MLP answer-axis feedback (paper Eq. tiers).

Notation follows paper/acl/sections/method.tex.  For a gated MLP m(x)=W_d(g(a)*u), a=W_g z, u=W_u z,
z=gamma*x/r, the Jacobian is J_m=sum_i v_i r_i^T with writer column v_i=W_d[:,i] and reader
r_i=grad_x(g_i u_i) = r_i^gate + r_i^up.  Channel i contributes c_i(q)=(q.v_i)(r_i.q)/|q|^2 to
kappa(q)=q^T J_m q/|q|^2, and E_{q~N(0,I)} c_i(q)=tau_i/d with tau_i=r_i.v_i exactly.
"""
from contextlib import contextmanager
import copy
import math

import numpy as np
import torch

from trace_qa.branch_predictions import silu_derivative
from trace_qa.review_probes import activations

BRANCHES = ('gate', 'up')
CLASSES = ('iso', 'sigma', 'tok', 'ans', 'ctx', 'native')
TIERS = ('background', 'anisotropy', 'unembedding', 'answer_form', 'cue_relation', 'entity')


def _readers(block, x, Q, base):
    """Per-channel reader projections r_i.q for gate and up branches; x [d], Q [k,d] -> [k,F]."""
    gamma = block.post_attention_layernorm.weight
    H = x.shape[-1]
    r = torch.sqrt(x.square().mean() + block.post_attention_layernorm.variance_epsilon)
    xq = (Q @ x)[:, None] / (H * r ** 2)
    gread = torch.nn.functional.linear(Q * gamma, block.mlp.gate_proj.weight) / r - base['a'][None, :] * xq
    uread = torch.nn.functional.linear(Q * gamma, block.mlp.up_proj.weight) / r - base['u'][None, :] * xq
    cg = base['u'] * silu_derivative(base['a'])
    cu = base['g']
    return cg[None, :] * gread, cu[None, :] * uread


@torch.inference_mode()
def channel_terms(block, x, Q, base=None, permutation=None):
    """c_i(q) for each direction and channel, split by branch: dict of [k,F].

    ``permutation`` re-pairs writers: channel i is written by column permutation[i]."""
    base = activations(block, x) if base is None else base
    reader_gate, reader_up = _readers(block, x, Q, base)
    vq = Q @ block.mlp.down_proj.weight
    if permutation is not None:
        vq = vq[:, permutation]
    norm = Q.square().sum(-1, keepdim=True)
    return {'gate': vq * reader_gate / norm, 'up': vq * reader_up / norm}


@torch.inference_mode()
def channel_trace(block, x, base=None, permutation=None):
    """tau_i split by branch, [F] each; sum(tau)/d is the exact isotropic mean of kappa."""
    base = activations(block, x) if base is None else base
    wg, wu, wd = block.mlp.gate_proj.weight, block.mlp.up_proj.weight, block.mlp.down_proj.weight
    gamma = block.post_attention_layernorm.weight
    H = x.shape[-1]
    r = torch.sqrt(x.square().mean() + block.post_attention_layernorm.variance_epsilon)
    writers = wd.T if permutation is None else wd.T[permutation]
    xv = writers @ x
    cg = base['u'] * silu_derivative(base['a'])
    cu = base['g']
    gate = cg * ((wg * gamma * writers).sum(-1) / r - base['a'] * xv / (H * r ** 2))
    up = cu * ((wu * gamma * writers).sum(-1) / r - base['u'] * xv / (H * r ** 2))
    return {'gate': gate, 'up': up}


@torch.inference_mode()
def class_kappa(block, x, Q, base=None, permutation=None, keep=None):
    """kappa per direction and branch ([k] each), optionally restricted to retained channels."""
    terms = channel_terms(block, x, Q, base, permutation)
    if keep is not None:
        terms = {b: t * keep for b, t in terms.items()}
    return {b: t.sum(-1) for b, t in terms.items()}


@torch.inference_mode()
def isotropic_kappa(block, x, base=None, permutation=None, keep=None):
    trace = channel_trace(block, x, base, permutation)
    if keep is not None:
        trace = {b: t * keep for b, t in trace.items()}
    return {b: t.sum() / x.shape[-1] for b, t in trace.items()}


def mlp_function(block):
    def f(x):
        return block.mlp(block.post_attention_layernorm(x))
    return f


# ---------------------------------------------------------------- direction classes

def sigma_directions(attention_states, count, seed):
    """Gaussian directions with the empirical covariance of natural attention updates.

    With n<d centred samples A, q=A^T z/sqrt(n-1), z~N(0,I_n), has covariance exactly A^T A/(n-1)."""
    centred = attention_states - attention_states.mean(0, keepdim=True)
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    z = torch.randn(count, len(centred), generator=generator, dtype=torch.float64)
    return (z.to(centred) @ centred) / math.sqrt(max(len(centred) - 1, 1))


def isotropic_directions(count, width, seed, like):
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    return torch.randn(count, width, generator=generator, dtype=torch.float64).to(like)


def frequency_bins(vocab_size, counts=None, resolution=4):
    """Log-frequency bins.  Without corpus counts, BPE rank (token id) is the frequency proxy:
    earlier merges are more frequent, so floor(resolution*log2(id+2)) gives quarter-octave bins."""
    if counts is not None:
        values = np.zeros(vocab_size)
        for token, count in counts.items():
            if int(token) < vocab_size:
                values[int(token)] = count
        return -np.floor(resolution * np.log2(values + 1)).astype(int)
    return np.floor(resolution * np.log2(np.arange(vocab_size) + 2)).astype(int)


def valid_token_mask(tokenizer, vocab_rows):
    valid = np.zeros(vocab_rows, bool)
    limit = min(len(tokenizer), vocab_rows) if tokenizer is not None else vocab_rows
    valid[:limit] = True
    if tokenizer is not None:
        for token in tokenizer.all_special_ids:
            if token < vocab_rows:
                valid[token] = False
    return valid


def token_contrast_pairs(own, donor, bins, valid, count, seed, widen=8):
    """Vocabulary pairs (a,b) drawn from the native tokens' log-frequency bins; native tokens excluded."""
    rng = np.random.default_rng(int(seed))
    allowed = valid.copy()
    allowed[[own, donor]] = False
    pools = []
    for token in (donor, own):
        for width in range(widen + 1):
            members = np.flatnonzero(allowed & (np.abs(bins - bins[token]) <= width))
            if len(members) >= 2:
                break
        pools.append(members)
    pairs = []
    while len(pairs) < count:
        a, b = int(rng.choice(pools[0])), int(rng.choice(pools[1]))
        if a != b:
            pairs.append((a, b))
    return pairs


def answer_axis(model, own, donor):
    """p = gamma_final * (U_donor - U_own) for token ids or tensors of ids."""
    return model.model.norm.weight * (model.lm_head.weight[donor] - model.lm_head.weight[own])


def stable_seed(*parts):
    import hashlib
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:12], 16)


# ---------------------------------------------------------------- tiers

def tiers(means):
    """Telescoping tiers from class means {class: value}; they sum to means['native']."""
    return {'background': means['iso'], 'anisotropy': means['sigma'] - means['iso'],
            'unembedding': means['tok'] - means['sigma'], 'answer_form': means['ans'] - means['tok'],
            'cue_relation': means['ctx'] - means['ans'], 'entity': means['native'] - means['ctx']}


@torch.inference_mode()
def state_decomposition(block, x, native_axis, directions, base=None, permutation=None, keep=None):
    """Branch-resolved class kappas at one state.

    ``directions`` maps class names (sigma, tok) to [k,d] tensors; the cross-pair classes
    (ans, ctx) are produced separately by ``pair_axis_kappa`` so they can be bootstrapped jointly."""
    base = activations(block, x) if base is None else base
    out = {}
    iso = isotropic_kappa(block, x, base, permutation, keep)
    native = class_kappa(block, x, native_axis[None, :], base, permutation, keep)
    for branch in BRANCHES:
        out[('iso', branch)] = float(iso[branch])
        out[('native', branch)] = float(native[branch][0])
    for name, Q in directions.items():
        values = class_kappa(block, x, Q, base, permutation, keep)
        for branch in BRANCHES:
            out[(name, branch)] = float(values[branch].mean())
    return out


@torch.inference_mode()
def pair_axis_kappa(block, x, axes, base=None, permutation=None, keep=None, chunk=64):
    """kappa of this state along every panel pair axis: dict branch -> [P]."""
    base = activations(block, x) if base is None else base
    parts = {b: [] for b in BRANCHES}
    for start in range(0, len(axes), chunk):
        values = class_kappa(block, x, axes[start:start + chunk], base, permutation, keep)
        for b in BRANCHES:
            parts[b].append(values[b])
    return {b: torch.cat(v) for b, v in parts.items()}


def context_mask(pairs):
    """[N,P] masks of eligible comparison axes: other pairs (ans) and other pairs sharing cue and relation (ctx)."""
    P = len(pairs)
    N = 2 * P
    own = np.arange(N) // 2
    ans = np.ones((N, P), bool)
    ans[np.arange(N), own] = False
    subjects = [{str(p['left']['subj_id']), str(p['right']['subj_id'])} for p in pairs]
    for i in range(N):
        for j in range(P):
            if subjects[own[i]] & subjects[j]:
                ans[i, j] = False
    keys = [(p['relation'], p['contexts'][0]['cue_token_id']) for p in pairs]
    ctx = ans & np.array([[keys[i // 2] == keys[j] for j in range(P)] for i in range(N)])
    return ans, ctx


def joint_tier_bootstrap(statistics, per_state, ans_matrix, ans_mask, ctx_mask, margin=0.01):
    """Tier means with joint component resampling of states and comparison axes.

    per_state: {class: [N]} for iso/sigma/tok/native; ans_matrix: [N,P].  Rows without any
    cue/relation-matched axis are excluded from the full telescoping set (reported separately)."""
    labels = statistics.labels
    weights = statistics.weights
    matrix = np.asarray(ans_matrix, float)
    N, P = matrix.shape
    row_weights = weights[:, labels].T
    axis_weights = weights[:, labels[::2]].T

    def other_mean(mask, w):
        den = mask @ w
        num = np.where(mask, matrix, 0) @ w
        return np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)

    point = {name: np.asarray(per_state[name], float) for name in ('iso', 'sigma', 'tok', 'native')}
    ones = np.ones((P, 1))
    point['ans'] = other_mean(ans_mask, ones)[:, 0]
    point['ctx'] = other_mean(ctx_mask, ones)[:, 0]
    draws = {name: np.repeat(point[name][:, None], len(weights), 1) for name in ('iso', 'sigma', 'tok', 'native')}
    draws['ans'] = other_mean(ans_mask, axis_weights)
    draws['ctx'] = other_mean(ctx_mask, axis_weights)
    full_rows = np.all([np.isfinite(point[c]) for c in CLASSES], axis=0)
    result = {'states': int(N), 'states_with_context_axes': int(full_rows.sum())}

    def summarize(values, value_draws, rows):
        rows = rows & np.isfinite(values)
        if not rows.any():
            return None
        w = row_weights * rows[:, None] * np.isfinite(value_draws)
        norm = w.sum(0)
        samples = np.nansum(np.where(w > 0, value_draws, 0) * w, axis=0) / np.maximum(norm, 1)
        samples = samples[norm > 0]
        summary = statistics.summarize(np.where(rows, values, np.nan))
        lo90, hi90 = np.quantile(samples, [.05, .95])
        summary.update(ci95=np.quantile(samples, [.025, .975]).tolist(), ci90=[float(lo90), float(hi90)],
                       tost_margin=margin, equivalent=bool(lo90 > -margin and hi90 < margin))
        return summary

    tier_point = tiers(point)
    tier_draws = tiers(draws)
    result['tiers'] = {name: summarize(tier_point[name], tier_draws[name], full_rows) for name in TIERS}
    result['classes'] = {name: summarize(point[name], draws[name], full_rows) for name in CLASSES}
    all_rows = np.isfinite(point['ans'])
    result['entity_vs_answer_form_all_states'] = summarize(point['native'] - point['ans'], draws['native'] - draws['ans'], all_rows)
    result['telescoping_max_abs_error'] = float(np.nanmax(np.abs(sum(tier_point.values()) - point['native'])[full_rows])) if full_rows.any() else None
    return result


# ---------------------------------------------------------------- channel selection and ablation

@torch.inference_mode()
def excess_contributions(block, x, native_axis, token_axes, base=None):
    """e_i = c_i(q*) - mean_tok c_i(q), summed over branches; plus tau_i and activations."""
    base = activations(block, x) if base is None else base
    native = channel_terms(block, x, native_axis[None, :], base)
    tokens = channel_terms(block, x, token_axes, base)
    excess = sum(native[b][0] - tokens[b].mean(0) for b in BRANCHES)
    trace = channel_trace(block, x, base)
    return {'excess': excess, 'native_terms': sum(native[b][0] for b in BRANCHES),
            'trace': trace['gate'] + trace['up'], 'features': base['g'] * base['u']}


def select_cores(mean_excess, mean_trace, sizes):
    """Excess core: most negative mean e_i.  Background core: most negative mean tau_i."""
    excess_order = np.argsort(mean_excess, kind='stable')
    trace_order = np.argsort(mean_trace, kind='stable')
    return {f'excess_{k}': excess_order[:k].tolist() for k in sizes} | {f'background_{k}': trace_order[:k].tolist() for k in sizes}


def matched_random_sets(core, activation, trace, repeats, seed, bins=5, exclude=()):
    """Random channel sets matched to ``core`` within quantile strata of (log activation, |tau|)."""
    rng = np.random.default_rng(int(seed))
    width = len(activation)

    def quantile_bin(values):
        edges = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])
        return np.searchsorted(edges, values, side='right')

    a = quantile_bin(np.log(np.asarray(activation) + 1e-12))
    t = quantile_bin(np.abs(np.asarray(trace)))
    blocked = set(int(i) for i in core) | set(int(i) for i in exclude)
    sets = []
    for _ in range(repeats):
        used = set()
        chosen = []
        for channel in core:
            for radius in range(bins):
                candidates = [i for i in range(width) if i not in blocked and i not in used
                              and max(abs(a[i] - a[channel]), abs(t[i] - t[channel])) <= radius]
                if candidates:
                    break
            pick = int(rng.choice(candidates))
            used.add(pick)
            chosen.append(pick)
        sets.append(chosen)
    strata = {'activation_bin': a.tolist(), 'trace_bin': t.tolist()}
    return sets, strata


def keep_mask(width, indices, like):
    keep = torch.ones(width, dtype=like.dtype, device=like.device)
    if len(indices):
        keep[torch.as_tensor(list(indices), device=like.device)] = 0
    return keep


def mean_specification(indices, values, device):
    index = torch.as_tensor(list(indices), dtype=torch.long, device=device)
    return {'kind': 'mean', 'indices': index, 'values': torch.as_tensor(values, device=device)[index]}


@contextmanager
def mean_ablation(down_proj, indices, values):
    """Replace selected g*u features by fixed values at every position (prefill and cached decoding).

    The final MLP writes only to the residual stream after the last attention layer, so the KV cache
    is unaffected and cached generation equals a full forward under the same ablation."""
    index = torch.as_tensor(list(indices), dtype=torch.long, device=down_proj.weight.device)
    fill = torch.as_tensor(values, device=down_proj.weight.device)[index]
    state = {'calls': 0}

    def hook(module, args):
        state['calls'] += 1
        features = args[0].clone()
        features[..., index] = fill.to(features.dtype)
        return (features, *args[1:])

    handle = down_proj.register_forward_pre_hook(hook) if len(index) else None
    try:
        yield state
    finally:
        if handle is not None:
            handle.remove()


@torch.inference_mode()
def ablated_mlp(block, x, indices, values):
    """Offline final-MLP output with mean-ablated channels."""
    base = activations(block, x)
    f = base['g'] * base['u']
    if len(indices):
        f = f.clone()
        index = torch.as_tensor(list(indices), device=x.device)
        f[..., index] = torch.as_tensor(values, device=x.device, dtype=f.dtype)[index]
    return torch.nn.functional.linear(f, block.mlp.down_proj.weight)


@torch.inference_mode()
def integrated_gain(block, x, axis, p, nodes=8, keep=None):
    """Gauss-Legendre approximation of beta=int_0^1 kappa(x+t v, p) dt for v parallel to p."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    t = (t + 1) / 2
    w = w / 2
    total = 0.
    for ti, wi in zip(t, w):
        values = class_kappa(block, x + float(ti) * axis, p[None, :], keep=keep)
        total += wi * float(values['gate'][0] + values['up'][0])
    return total


def random_init_block(block, std, seed):
    """Copy of a decoder block with freshly initialised weights (HF Llama/Qwen convention)."""
    clone = copy.deepcopy(block)
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    for name, parameter in clone.named_parameters():
        if parameter.dim() >= 2:
            parameter.data.copy_(torch.randn(parameter.shape, generator=generator, dtype=torch.float64).to(parameter) * std)
        elif name.endswith('weight'):
            parameter.data.fill_(1.)
        else:
            parameter.data.zero_()
    return clone


# ---------------------------------------------------------------- behavior

def calibration(confidence, correct, bins=10):
    c = np.asarray(confidence, float)
    y = np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(c, edges[1:-1]), 0, bins - 1)
    ece = sum(abs(c[index == b].mean() - y[index == b].mean()) * (index == b).mean() for b in range(bins) if (index == b).any())
    return {'ece': float(ece), 'brier': float(np.mean((c - y) ** 2)), 'accuracy': float(y.mean()), 'confidence': float(c.mean()), 'n': len(c)}


def gold_rank(scores, correct):
    """1-based rank of the best correct candidate by score (None if the pool has no correct candidate)."""
    scores = np.asarray(scores, float)
    correct = np.asarray(correct, bool)
    if not correct.any():
        return None
    best = scores[correct].max()
    return int(1 + (scores > best).sum())


def rescue_break(native_correct, ablated_correct, eligible=None):
    n = np.asarray(native_correct, bool)
    a = np.asarray(ablated_correct, bool)
    e = np.ones_like(n) if eligible is None else np.asarray(eligible, bool)
    count = max(int(e.sum()), 1)
    return {'rescues': int((~n & a & e).sum()), 'breaks': int((n & ~a & e).sum()),
            'rescue_rate': float((~n & a & e).sum() / count), 'break_rate': float((n & ~a & e).sum() / count), 'eligible': int(e.sum())}
