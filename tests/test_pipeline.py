"""Automated unit, causality, privacy, and metric tests for sepsis-fed.

Run:
    pytest -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import NUM_FEATURES, NUM_KG_NODES
from data.preprocess import _build_windows, _compute_delta_t
from eval.metrics import bootstrap_ci, compute_physionet_utility_score
from federated.client import apply_dp_update_mechanism, estimate_dp_epsilon
from federated.utils import get_model_parameters, set_model_parameters
from kg.build_kg import build_knowledge_graph, build_random_ablation_kg
from models.fusion import build_model
from train_fed import fedavg_aggregate


def test_delta_t_and_window_strict_causality():
    """Perturbing future row t+1 must NOT alter features, obs, or delta-t at hour t."""
    rng = np.random.default_rng(0)
    X_a = rng.normal(size=(12, NUM_FEATURES)).astype(np.float32)
    obs_a = (rng.random(size=(12, NUM_FEATURES)) > 0.4).astype(np.float32)
    X_a[obs_a == 0] = np.nan
    y = np.zeros(12, dtype=np.int64)

    # Create B by drastically modifying future hours t >= 6
    X_b = X_a.copy()
    obs_b = obs_a.copy()
    X_b[6:] = 99.0
    obs_b[6:] = 1.0

    dt_a = _compute_delta_t(obs_a)
    dt_b = _compute_delta_t(obs_b)
    stats = {
        "median": np.zeros(NUM_FEATURES, dtype=np.float32),
        "mean": np.zeros(NUM_FEATURES, dtype=np.float32),
        "std": np.ones(NUM_FEATURES, dtype=np.float32),
    }

    wa = _build_windows([(X_a, obs_a, dt_a, y, "p1")], stats, window_size=8, stride=1)
    wb = _build_windows([(X_b, obs_b, dt_b, y, "p1")], stats, window_size=8, stride=1)

    for key in ("X", "obs", "dt", "mask"):
        assert np.allclose(wa[key][:6], wb[key][:6], atol=0.0), f"Future leakage detected in {key}!"


@pytest.mark.parametrize("num_streams", [1, 2, 3])
@pytest.mark.parametrize("use_kg", [False, True])
def test_model_forward_shapes_all_streams(num_streams: int, use_kg: bool):
    """Models must handle 40 (val), 80 (val+obs), and 120 (val+obs+dt) channels cleanly."""
    kg = build_knowledge_graph() if use_kg else None
    model = build_model(
        use_kg=use_kg,
        kg_data=kg,
        input_dim=NUM_FEATURES * num_streams,
        num_clinical_features=NUM_FEATURES,
        d_model=16,
        nhead=4,
        transformer_layers=1,
        kg_layers=1,
    )
    x = torch.randn(4, 12, NUM_FEATURES * num_streams)
    mask = torch.zeros(4, 12, dtype=torch.bool)
    mask[:, :3] = True
    logits, attn = model(x, padding_mask=mask, return_attention=True)
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()
    if use_kg:
        assert attn.shape == (4, NUM_KG_NODES)
        assert torch.allclose(attn.sum(dim=-1), torch.ones(4), atol=1e-4)
        assert model.kg_encoder.backend_name == "torch_rgat"
    else:
        assert attn is None


def test_random_kg_ablation_preserves_shape():
    kg = build_knowledge_graph()
    rand_kg = build_random_ablation_kg(kg, seed=7)
    assert rand_kg["edge_index"].shape == kg["edge_index"].shape
    assert rand_kg["edge_type"].shape == kg["edge_type"].shape
    non_self = kg["edge_type"] >= 0
    assert not torch.equal(rand_kg["edge_index"][:, non_self], kg["edge_index"][:, non_self])


def test_physionet_utility_score_sanity():
    # One septic stay (label switches to 1 at hour 12 => t_sepsis = 18) + one non-septic stay
    y_sep = np.zeros(24, dtype=np.int64)
    y_sep[12:] = 1
    y_neg = np.zeros(24, dtype=np.int64)
    y = np.concatenate([y_sep, y_neg])
    pids = np.array(["p_sep"] * 24 + ["p_neg"] * 24)
    hours = np.concatenate([np.arange(24), np.arange(24)])

    # Inaction = 0.0 exactly
    assert np.isclose(compute_physionet_utility_score(y, np.zeros_like(y), pids, hours), 0.0)

    # Optimal early alerts = 1.0 exactly (hours 6..21 inclusive on septic patient)
    optimal = np.zeros_like(y)
    optimal[6:22] = 1
    assert np.isclose(compute_physionet_utility_score(y, optimal, pids, hours), 1.0)

    # All false alarms on negative stay => strictly negative
    bad = np.zeros_like(y)
    bad[24:] = 1
    assert compute_physionet_utility_score(y, bad, pids, hours) < 0.0


def test_patient_clustered_bootstrap_ci():
    rng = np.random.default_rng(1)
    pids = np.repeat([f"p{i}" for i in range(40)], 10)
    y = np.repeat(([1] * 8 + [0] * 32), 10)
    p = np.clip(0.2 + 0.55 * y + rng.normal(0, 0.15, size=len(y)), 0.0, 1.0)
    res = bootstrap_ci(y, p, patient_ids=pids, n_bootstrap=50, seed=42)
    assert res["method"] == "patient_clustered"
    assert 0.0 <= res["auroc"]["low"] <= res["auroc"]["high"] <= 1.0
    assert 0.0 <= res["auprc"]["low"] <= res["auprc"]["high"] <= 1.0


def test_dp_clipping_and_epsilon():
    glb = [np.zeros((10, 10), dtype=np.float32)]
    loc = [np.full((10, 10), 10.0, dtype=np.float32)]  # L2 norm = 100
    clipped_no_noise, pre_norm = apply_dp_update_mechanism(
        glb, loc, max_norm=2.0, noise_multiplier=0.0
    )
    assert np.isclose(pre_norm, 100.0, atol=1e-3)
    post_norm = float(np.sqrt(np.sum(clipped_no_noise[0] ** 2)))
    assert np.isclose(post_norm, 2.0, atol=1e-3)

    eps_high = estimate_dp_epsilon(noise_multiplier=0.5, num_rounds=10)
    eps_low = estimate_dp_epsilon(noise_multiplier=2.0, num_rounds=10)
    assert np.isfinite(eps_high) and np.isfinite(eps_low)
    assert eps_low < eps_high


def test_fedavg_roundtrip():
    m1 = build_model(use_kg=False, input_dim=NUM_FEATURES, d_model=16, nhead=4, transformer_layers=1)
    m2 = build_model(use_kg=False, input_dim=NUM_FEATURES, d_model=16, nhead=4, transformer_layers=1)
    p1 = get_model_parameters(m1)
    p2 = [arr + 2.0 for arr in p1]
    agg = fedavg_aggregate([(p1, 100), (p2, 100)])
    set_model_parameters(m2, agg)
    for a, b in zip(p1, get_model_parameters(m2)):
        assert np.allclose(a + 1.0, b, atol=1e-5)
