"""Unit tests for the OVTAS++ modules: CGE, FAES++, TC-SMTS."""

import numpy as np
import pytest

from ovtas.stage1_faes.faes_pp import (
    FAESPlusPlusConfig,
    compute_faes_pp,
    temperature_self_attention,
)
from ovtas.stage1_faes.grounding import (
    CompoundGrounding,
    column_normalize,
    compound_prompts,
    gerund,
    logsumexp_pool,
)
from ovtas.stage1_faes.similarity import l2_normalize
from ovtas.stage2_smts.sinkhorn import log_sinkhorn, unbalanced_log_sinkhorn
from ovtas.stage2_smts.tc_smts import TCSMTSConfig, decode_tc_smts, viterbi_decode


# --------------------------------------------------------------------- CGE

def test_gerund_handles_irregular_and_regular_verbs():
    assert gerund("pour") == "pouring"
    assert gerund("take") == "taking"      # trailing 'e' dropped
    assert gerund("stir") == "stirring"


def test_compound_prompts_describe_background_rather_than_naming_it():
    prompts = compound_prompts("background")
    assert all("background" != p for p in prompts[:1])
    assert any("no action" in p or "no hand activity" in p for p in prompts)


def test_compound_prompts_join_verb_and_noun():
    prompts = compound_prompts("pour coffee")
    assert all("pouring coffee" in p for p in prompts)


def test_logsumexp_pool_approaches_max_as_temperature_falls():
    S = np.array([[0.1, 0.9, 0.3]])
    pooled = logsumexp_pool(S, [[0, 1, 2]], temperature=1e-4)
    assert pooled.shape == (1, 1)
    assert pooled[0, 0] == pytest.approx(0.9, abs=1e-3)


def test_logsumexp_pool_is_stable_at_tiny_temperature():
    S = np.random.default_rng(0).normal(size=(50, 8))
    assert np.all(np.isfinite(logsumexp_pool(S, [[0, 1, 2], [3, 4], [5, 6, 7]], 1e-3)))


def test_column_normalize_standardizes_each_column_over_time():
    S = np.random.default_rng(0).normal(loc=[5.0, -2.0, 0.0], scale=[3.0, 0.5, 1.0], size=(500, 3))
    Z = column_normalize(S)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(Z.std(axis=0), 1.0, atol=1e-3)


def test_column_normalize_removes_a_constant_prompt_offset():
    # A globally "hot" prompt must not win on offset alone.
    rng = np.random.default_rng(1)
    S = rng.normal(size=(200, 2))
    S[:, 0] += 10.0
    Z = column_normalize(S)
    assert abs(Z[:, 0].mean() - Z[:, 1].mean()) < 1e-6


def test_column_normalize_does_not_by_itself_fix_group_size_bias():
    # Two groups from the SAME distribution, sizes 1 and 20. A soft
    # max-pool prefers the larger group, and standardizing the *input*
    # columns does not change that -- both groups are already standard
    # normal. Documented explicitly so the limitation is not re-lost.
    rng = np.random.default_rng(2)
    S = rng.normal(size=(4000, 21))
    groups = [[0], list(range(1, 21))]
    raw = logsumexp_pool(S, groups, temperature=0.01)
    normed = logsumexp_pool(column_normalize(S), groups, temperature=0.01)
    assert (raw[:, 1] > raw[:, 0]).mean() > 0.9
    assert (normed[:, 1] > normed[:, 0]).mean() > 0.9


def test_normalize_pooled_cancels_group_size_bias():
    rng = np.random.default_rng(12)
    S = rng.normal(size=(4000, 21))
    mapping = {f"c{i}": ("small" if i == 0 else "large") for i in range(21)}
    g = CompoundGrounding.from_mapping(mapping, ["small", "large"])
    fair = g.pool(S, normalize_pooled=True)
    large_wins = (fair[:, 1] > fair[:, 0]).mean()
    assert 0.45 < large_wins < 0.55  # unbiased coin flip


def test_grounding_pool_normalizes_by_default():
    mapping = {"pour coffee": "pour", "pour water": "pour", "take cup": "take"}
    g = CompoundGrounding.from_mapping(mapping, ["pour", "take"])
    S = np.random.default_rng(3).normal(size=(50, 3))
    S[:, 2] += 8.0  # inflate the single 'take' compound
    with_norm = g.pool(S)
    without = g.pool(S, column_normalize_first=False)
    assert (without.argmax(axis=1) == 1).mean() > 0.95   # offset dominates
    assert (with_norm.argmax(axis=1) == 1).mean() < 0.95


def test_compound_grounding_partitions_every_compound_column():
    mapping = {"pour coffee": "pour", "pour water": "pour", "take cup": "take"}
    g = CompoundGrounding.from_mapping(mapping, ["pour", "take"])
    assert sorted(c for grp in g.groups for c in grp) == [0, 1, 2]
    assert len(g.groups[0]) == 2 and len(g.groups[1]) == 1


# ------------------------------------------------------------------ FAES++

def test_temperature_attention_is_selective_unlike_sqrt_d_scaling():
    # Two tight clusters; a frame must attend to its own cluster.
    rng = np.random.default_rng(0)
    a = l2_normalize(rng.normal(size=(1, 64)))
    b = l2_normalize(rng.normal(size=(1, 64)))
    X = l2_normalize(np.vstack([np.repeat(a, 5, 0), np.repeat(b, 5, 0)]))
    _, attn = temperature_self_attention(X, tau_self=0.05, temporal_window=None)
    assert attn[0, :5].sum() > 0.9      # own cluster dominates
    assert attn[0, 5:].sum() < 0.1


def test_attention_window_masks_distant_frames():
    X = l2_normalize(np.random.default_rng(1).normal(size=(20, 16)))
    _, attn = temperature_self_attention(X, tau_self=0.05, temporal_window=2)
    assert attn[10, :8].sum() == pytest.approx(0.0)
    assert attn[10, 8:13].sum() == pytest.approx(1.0)


def test_attention_rows_are_distributions():
    X = l2_normalize(np.random.default_rng(2).normal(size=(12, 8)))
    _, attn = temperature_self_attention(X, tau_self=0.05, temporal_window=3)
    assert np.allclose(attn.sum(axis=1), 1.0)
    assert np.all(attn >= 0)


def test_zero_fusion_weight_recovers_plain_faes():
    X = l2_normalize(np.random.default_rng(3).normal(size=(9, 8)))
    A = l2_normalize(np.random.default_rng(4).normal(size=(4, 8)))
    out = compute_faes_pp(X, A, FAESPlusPlusConfig(fusion_weight=0.0), already_normalized=True)
    assert np.allclose(out.similarity, X @ A.T)


def test_fusion_stays_within_the_convex_hull_of_its_two_terms():
    X = l2_normalize(np.random.default_rng(5).normal(size=(15, 8)))
    A = l2_normalize(np.random.default_rng(6).normal(size=(3, 8)))
    out = compute_faes_pp(X, A, FAESPlusPlusConfig(fusion_weight=0.5), already_normalized=True)
    lo = np.minimum(out.raw_similarity, out.smoothed_similarity)
    hi = np.maximum(out.raw_similarity, out.smoothed_similarity)
    assert np.all(out.similarity >= lo - 1e-9) and np.all(out.similarity <= hi + 1e-9)


# ------------------------------------------------------------------ TC-SMTS

def test_unbalanced_sinkhorn_preserves_the_frame_marginal():
    cost = np.random.default_rng(7).random((40, 5))
    pi = unbalanced_log_sinkhorn(cost, epsilon=0.07, lambda_actions=0.5).coupling
    assert np.allclose(pi.sum(axis=1), 1.0 / 40, rtol=1e-3)


def test_large_lambda_recovers_the_balanced_solution():
    cost = np.random.default_rng(8).random((30, 4))
    relaxed = unbalanced_log_sinkhorn(cost, epsilon=0.1, lambda_actions=1e6, num_iters=400).coupling
    balanced = log_sinkhorn(cost, epsilon=0.1, num_iters=400).coupling
    assert np.allclose(relaxed, balanced, atol=1e-6)


def test_relaxed_marginal_lets_an_unsupported_action_go_unused():
    # Action 3 is far more costly everywhere; balanced OT must still
    # give it 1/N of the mass, the relaxed version need not.
    cost = np.full((60, 4), 0.1)
    cost[:, 3] = 5.0
    balanced = log_sinkhorn(cost, epsilon=0.07).coupling.sum(axis=0)
    relaxed = unbalanced_log_sinkhorn(cost, epsilon=0.07, lambda_actions=0.05).coupling.sum(axis=0)
    assert balanced[3] == pytest.approx(0.25, rel=1e-3)
    assert relaxed[3] < balanced[3] / 10


def test_viterbi_with_no_penalty_matches_per_frame_argmax():
    logp = np.log(np.random.default_rng(9).dirichlet(np.ones(5), size=50))
    assert np.array_equal(viterbi_decode(logp, 0.0), logp.argmax(axis=1))


def test_viterbi_penalty_suppresses_isolated_flicker():
    logp = np.log(np.tile([0.7, 0.3], (21, 1)))
    logp[10] = np.log([0.3, 0.7])          # one dissenting frame
    assert viterbi_decode(logp, 0.0)[10] == 1
    assert np.all(viterbi_decode(logp, 5.0) == 0)


def test_viterbi_segment_count_is_monotone_in_the_penalty():
    logp = np.log(np.random.default_rng(10).dirichlet(np.ones(4), size=300))
    counts = [
        1 + int((viterbi_decode(logp, p)[1:] != viterbi_decode(logp, p)[:-1]).sum())
        for p in (0.0, 1.0, 5.0, 20.0)
    ]
    assert counts == sorted(counts, reverse=True)


def test_decode_tc_smts_returns_one_label_per_frame_in_range():
    S = np.random.default_rng(11).normal(size=(80, 6))
    out = decode_tc_smts(S, TCSMTSConfig(switch_penalty=5.0))
    assert out.labels.shape == (80,)
    assert out.labels.min() >= 0 and out.labels.max() < 6


def test_transport_is_off_by_default_and_skips_the_sinkhorn_solve():
    S = np.random.default_rng(20).normal(size=(60, 5))
    out = decode_tc_smts(S, TCSMTSConfig())
    assert out.sinkhorn.num_iters == 0
    assert out.coupling.shape == (60, 5)
    assert np.allclose(out.coupling.sum(axis=1), 1.0)


def test_enabling_transport_runs_the_solver_and_still_decodes():
    S = np.random.default_rng(21).normal(size=(60, 5))
    out = decode_tc_smts(S, TCSMTSConfig(use_transport=True, switch_penalty=5.0))
    assert out.sinkhorn.num_iters > 0
    assert out.labels.shape == (60,)


def test_decoding_without_transport_is_invariant_to_action_column_order():
    # No diagonal prior means no dependence on which column an action
    # occupies -- the property that makes OVTAS++ seed-deterministic.
    rng = np.random.default_rng(22)
    S = rng.normal(size=(120, 6))
    perm = rng.permutation(6)
    base = decode_tc_smts(S, TCSMTSConfig(switch_penalty=3.0)).labels
    shuffled = decode_tc_smts(S[:, perm], TCSMTSConfig(switch_penalty=3.0)).labels
    assert np.array_equal(perm[shuffled], base)


def test_decode_tc_smts_uses_fewer_labels_than_balanced_ot_would():
    # Only two actions are visually supported out of six.
    rng = np.random.default_rng(12)
    S = rng.normal(scale=0.1, size=(200, 6))
    S[:100, 0] += 3.0
    S[100:, 1] += 3.0
    labels = decode_tc_smts(S, TCSMTSConfig(rho=0.15, switch_penalty=30.0)).labels
    assert len(np.unique(labels)) <= 3
