"""
data_simulator.py
------------------
Generates synthetic RTPlan objects AND a synthetic labeled training dataset
(features -> simulated gamma pass rate).

WHY THIS EXISTS (read this before trusting the numbers):
Real gamma-pass-rate prediction models must be trained on a physicist's own
measured QA history (TrueBeam/Halcyon + ArcCHECK/portal dosimetry results
etc.) because the relationship between complexity and pass rate is
machine-, detector-, and tolerance-specific. No public, general-purpose
"real" dataset ships with this tool. This module exists so that:

    1. The app is usable out-of-the-box for demonstration purposes.
    2. The regression pipeline (ml_predictor.py) has something to train on
       so you can see the full workflow end-to-end.
    3. You can inspect exactly how the synthetic labels were generated
       (see `_simulate_gamma_pass_rate`) and swap this out for your own
       CSV of real plans/QA results via the GUI's "Import Training Data"
       screen -- at which point predictions become genuinely yours.

The synthetic label function encodes the *direction* of published
correlations (higher modulation complexity/small apertures/leaf travel ->
lower gamma pass rate) but the exact coefficients are illustrative, not
clinically validated.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from .dicom_parser import RTPlan, Beam, ControlPoint


def generate_synthetic_plan(seed: int, complexity_level: str = "random") -> RTPlan:
    rng = np.random.default_rng(seed)
    n_pairs = 40
    boundaries = np.linspace(-100, 100, n_pairs + 1)

    if complexity_level == "simple":
        n_cp, jitter, gap_base = 30, 1.5, 60
    elif complexity_level == "complex":
        n_cp, jitter, gap_base = 178, 6.0, 12
    else:
        n_cp = rng.integers(20, 180)
        jitter = rng.uniform(1.0, 7.0)
        gap_base = rng.uniform(10, 65)

    beams = []
    n_beams = rng.integers(2, 6)
    technique = "VMAT" if n_cp > 60 else "IMRT"
    for b in range(n_beams):
        cps = []
        bank_a = -gap_base / 2 + rng.normal(0, 5, n_pairs)
        bank_b = gap_base / 2 + rng.normal(0, 5, n_pairs)
        gantry = rng.uniform(0, 360)
        for i in range(n_cp):
            bank_a = bank_a + rng.normal(0, jitter, n_pairs)
            bank_b = bank_b + rng.normal(0, jitter, n_pairs)
            bank_a = np.clip(bank_a, -100, 0)
            bank_b = np.clip(bank_b, 0, 100)
            leaf_positions = np.stack([bank_a, bank_b], axis=1)
            gantry_step = (360 / n_cp) if technique == "VMAT" else 0
            gantry = (gantry + gantry_step) % 360
            cps.append(ControlPoint(
                index=i, gantry_angle=gantry,
                cumulative_meterset_weight=i / max(n_cp - 1, 1),
                leaf_positions=leaf_positions,
            ))
        beam_mu = rng.uniform(150, 600)
        beams.append(Beam(
            beam_number=b + 1, beam_name=f"Beam {b+1}", beam_mu=beam_mu,
            technique=technique, leaf_boundaries=boundaries, control_points=cps,
        ))

    return RTPlan(plan_label=f"SyntheticPlan_{seed}", patient_id=f"SIM{seed:04d}", beams=beams)


def _simulate_gamma_pass_rate(features: dict, rng: np.random.Generator) -> float:
    """
    Encodes DIRECTION of known published relationships (not exact clinical
    coefficients): higher modulation complexity, more small apertures, more
    leaf travel, jaggier apertures -> lower gamma pass rate. Adds physical
    measurement noise. Clamped to [70, 100].
    """
    base = 99.5
    base -= (1 - features["mean_mcs"]) * 12          # low MCS -> lower pass rate
    base -= features["mean_small_aperture_score"] * 10
    base -= min(features["mean_leaf_travel_mm"] / 15.0, 1.0) * 6
    base -= min(features["mean_edge_metric"] / 3.0, 1.0) * 5
    base -= features.get("mean_gantry_speed_variability", 0) * 4
    base += rng.normal(0, 1.5)  # measurement noise
    return float(np.clip(base, 70.0, 100.0))


def generate_training_dataset(n_samples: int = 300, seed: int = 42) -> pd.DataFrame:
    """Builds a synthetic (features, gamma_pass_rate) dataset for bootstrap training."""
    from . import complexity_metrics as cm

    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_samples):
        level = rng.choice(["simple", "complex", "random"], p=[0.25, 0.25, 0.5])
        plan = generate_synthetic_plan(seed=i, complexity_level=level)
        feats = cm.compute_plan_complexity(plan)
        feats.pop("beam_details", None)
        feats.pop("plan_label", None)
        feats["gamma_pass_rate"] = _simulate_gamma_pass_rate(feats, rng)
        rows.append(feats)
    return pd.DataFrame(rows)
