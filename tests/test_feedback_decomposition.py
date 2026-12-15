import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from trace_qa import feedback_decomposition as fd
from trace_qa.local_causal import capture
from trace_qa.review_probes import activations
from trace_qa.review_statistics import ComponentStatistics
from trace_qa.runtime import LocalRunner


def tiny_model(layers=2, seed=43):
    torch.manual_seed(seed)
    config = Qwen2Config(vocab_size=40, hidden_size=12, intermediate_size=19, num_hidden_layers=layers,
                         num_attention_heads=3, num_key_value_heads=1)
    return Qwen2ForCausalLM(config).double().eval()


def jacobian(block, x):
    return torch.autograd.functional.jacobian(fd.mlp_function(block), x)


def test_channel_terms_branch_sum_and_trace_match_autograd():
    block = tiny_model().model.layers[-1]
    x = torch.randn(12, dtype=torch.double)
    Q = torch.randn(5, 12, dtype=torch.double)
    J = jacobian(block, x)
    terms = fd.channel_terms(block, x, Q)
    expected = torch.einsum('kd,de,ke->k', Q, J, Q) / Q.square().sum(-1)
    torch.testing.assert_close(terms['gate'].sum(-1) + terms['up'].sum(-1), expected, atol=1e-10, rtol=1e-10)
    trace = fd.channel_trace(block, x)
    torch.testing.assert_close(trace['gate'].sum() + trace['up'].sum(), torch.trace(J), atol=1e-10, rtol=1e-10)
    iso = fd.isotropic_kappa(block, x)
    torch.testing.assert_close(iso['gate'] + iso['up'], torch.trace(J) / 12, atol=1e-10, rtol=1e-10)


def test_isotropic_mean_of_channel_terms_is_trace_over_width():
    block = tiny_model().model.layers[-1]
    x = torch.randn(12, dtype=torch.double)
    Q = fd.isotropic_directions(60000, 12, 3, x)
    terms = fd.channel_terms(block, x, Q)
    trace = fd.channel_trace(block, x)
    empirical = (terms['gate'] + terms['up']).mean(0)
    target = (trace['gate'] + trace['up']) / 12
    assert float((empirical - target).abs().max()) < 0.05 * float(target.abs().max()) + 1e-3


def test_repairing_matches_explicitly_permuted_writer_and_keeps_activations():
    block = tiny_model().model.layers[-1]
    x = torch.randn(12, dtype=torch.double)
    Q = torch.randn(4, 12, dtype=torch.double)
    permutation = torch.randperm(19)
    base = activations(block, x)
    repaired = fd.class_kappa(block, x, Q, base, permutation)
    repaired_trace = fd.channel_trace(block, x, base, permutation)
    original = block.mlp.down_proj.weight.detach().clone()
    try:
        with torch.no_grad():
            block.mlp.down_proj.weight.copy_(original[:, permutation])
        explicit = fd.class_kappa(block, x, Q)
        J = jacobian(block, x)
        torch.testing.assert_close(activations(block, x)['g'], base['g'])
        assert torch.allclose(torch.linalg.svdvals(block.mlp.down_proj.weight), torch.linalg.svdvals(original))
    finally:
        with torch.no_grad():
            block.mlp.down_proj.weight.copy_(original)
    for b in fd.BRANCHES:
        torch.testing.assert_close(repaired[b], explicit[b], atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(repaired_trace['gate'].sum() + repaired_trace['up'].sum(), torch.trace(J), atol=1e-10, rtol=1e-10)


def test_mean_ablation_removes_channel_terms_from_jacobian():
    block = tiny_model().model.layers[-1]
    x = torch.randn(12, dtype=torch.double)
    Q = torch.randn(3, 12, dtype=torch.double)
    indices = [1, 5, 7]
    values = torch.randn(19, dtype=torch.double)
    keep = fd.keep_mask(19, indices, x)
    ablated = fd.class_kappa(block, x, Q, keep=keep)
    def masked_mlp(v):
        z = block.post_attention_layernorm(v)
        f = block.mlp.act_fn(block.mlp.gate_proj(z)) * block.mlp.up_proj(z)
        f = torch.where(keep.bool(), f, values)
        return block.mlp.down_proj(f)
    torch.testing.assert_close(masked_mlp(x), fd.ablated_mlp(block, x, indices, values), atol=1e-12, rtol=1e-12)
    J = torch.autograd.functional.jacobian(masked_mlp, x)
    expected = torch.einsum('kd,de,ke->k', Q, J, Q) / Q.square().sum(-1)
    torch.testing.assert_close(ablated['gate'] + ablated['up'], expected, atol=1e-10, rtol=1e-10)
    iso = fd.isotropic_kappa(block, x, keep=keep)
    torch.testing.assert_close(iso['gate'] + iso['up'], torch.trace(J) / 12, atol=1e-10, rtol=1e-10)


def test_integrated_local_gain_matches_finite_gain():
    block = tiny_model().model.layers[-1]
    x = torch.randn(12, dtype=torch.double)
    p = torch.randn(12, dtype=torch.double)
    axis = 0.2 * p
    m = fd.mlp_function(block)
    finite = float((p @ (m(x + axis) - m(x)) / (p @ axis)).detach())
    assert abs(fd.integrated_gain(block, x, axis, p, nodes=12) - finite) < 1e-8


def test_tiers_telescope_and_bootstrap_is_joint():
    pairs = []
    for i in range(6):
        pairs.append({'pair_id': str(i), 'relation': 'r' if i < 4 else 's', 'left': {'subj_id': 2 * i}, 'right': {'subj_id': 2 * i + 1},
                      'contexts': [{'cue_token_id': 1}]})
    rng = np.random.default_rng(0)
    statistics = ComponentStatistics(pairs, draws=200)
    per_state = {c: rng.normal(size=12) for c in ('iso', 'sigma', 'tok', 'native')}
    matrix = rng.normal(size=(12, 6))
    ans, ctx = fd.context_mask(pairs)
    assert not ans[np.arange(12), np.arange(12) // 2].any()
    assert ctx[0].sum() == 3 and ctx[-1].sum() == 1
    result = fd.joint_tier_bootstrap(statistics, per_state, matrix, ans, ctx)
    assert result['telescoping_max_abs_error'] < 1e-12
    total = sum(result['tiers'][t]['mean'] for t in fd.TIERS)
    assert abs(total - result['classes']['native']['mean']) < 1e-12
    assert set(result['tiers']['entity']) >= {'ci90', 'equivalent'}


def test_matched_random_sets_stay_within_strata():
    rng = np.random.default_rng(1)
    activation = rng.lognormal(size=200)
    trace = rng.normal(size=200)
    core = list(np.argsort(trace)[:8])
    sets, strata = fd.matched_random_sets(core, activation, trace, 4, seed=2)
    a, t = np.array(strata['activation_bin']), np.array(strata['trace_bin'])
    for chosen in sets:
        assert len(set(chosen)) == len(core) and not set(chosen) & set(core)
        assert all(a[c] == a[k] and t[c] == t[k] for c, k in zip(chosen, core))


def test_all_position_mean_ablation_matches_offline_and_cached_generation():
    runner = LocalRunner(tiny_model(layers=3, seed=17), None)
    runner.eos_ids = set()
    block = runner.model.model.layers[-1]
    ids = [2, 3, 4, 5]
    with fd.mean_ablation(block.mlp.down_proj, [], torch.zeros(19, dtype=torch.double)) as state:
        noop = capture(runner, ids, 0)
    native = capture(runner, ids, 0)
    torch.testing.assert_close(noop['logits'], native['logits'], atol=0, rtol=0)
    assert state['calls'] == 0
    values = torch.randn(19, dtype=torch.double)
    indices = [0, 4, 9]
    with fd.mean_ablation(block.mlp.down_proj, indices, values) as state:
        ablated = capture(runner, ids, 0)
        generated = runner.generate(ids, 4)
        full = runner.full_teacher_logprobs(ids, generated.answer_token_ids)
    torch.testing.assert_close(ablated['m'], fd.ablated_mlp(block, ablated['x'], indices, values), atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(generated.token_logprobs, full, atol=1e-8)
    spec = fd.mean_specification(indices, values, runner.device)
    online = capture(runner, ids, 0, specification=spec)
    torch.testing.assert_close(online['logits'], ablated['logits'], atol=1e-10, rtol=1e-10)
    assert not block.mlp.down_proj._forward_pre_hooks


def test_behavior_metrics():
    assert fd.gold_rank([-1., -.5, -2.], [True, False, True]) == 2
    assert fd.gold_rank([-1.], [False]) is None
    summary = fd.rescue_break([1, 0, 0, 1], [1, 1, 0, 0])
    assert summary['rescues'] == 1 and summary['breaks'] == 1
    cal = fd.calibration([1., 0.], [1, 0])
    assert cal['ece'] == 0 and cal['brier'] == 0


def test_token_contrasts_exclude_native_and_respect_bins():
    bins = fd.frequency_bins(1000)
    valid = np.ones(1000, bool)
    pairs = fd.token_contrast_pairs(10, 500, bins, valid, 32, seed=0)
    assert all(a not in (10, 500) and b not in (10, 500) for a, b in pairs)
    assert all(abs(bins[a] - bins[500]) <= 1 and abs(bins[b] - bins[10]) <= 1 for a, b in pairs)
