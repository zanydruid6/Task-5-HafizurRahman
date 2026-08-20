"""
rule_based_scorer.py
---------------------
Transparent, clinically-interpretable rule-based scoring layer (P1).

Rather than a black box, each contributing metric is normalized to a 0-100
"risk contribution" and combined with clinically-motivated weights. Weights
are exposed and editable so a physicist can tune them to their own machine /
QA device without retraining the ML model. This score is deliberately
*interpretable* -- it is meant to be read and defended in a physics chart
check, unlike the regression model's prediction alone.

Default weights are informed by published correlations between MCS/SAS/LT
and gamma pass rate (higher modulation complexity, smaller apertures, and
higher leaf travel per MU are consistently associated with lower gamma pass
rates in the literature) -- but they are heuristic starting points, not a
validated clinical standard, and should be locally calibrated.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict

DEFAULT_WEIGHTS = {
    "mcs_inv": 0.30,          # low MCS (high modulation) -> higher risk
    "small_aperture": 0.20,   # more small apertures -> higher risk
    "leaf_travel": 0.15,      # more leaf travel per CP -> higher risk
    "edge_metric": 0.15,      # jagged apertures -> higher risk
    "mu_per_cp": 0.10,        # very low MU/CP -> dosimetric noise risk
    "gantry_speed_var": 0.10, # VMAT gantry speed variability -> higher risk
}

RISK_BANDS = [
    (0, 30, "Low", "#2ecc71"),
    (30, 55, "Moderate", "#f1c40f"),
    (55, 75, "High", "#e67e22"),
    (75, 101, "Very High", "#e74c3c"),
]


@dataclass
class ComplexityScoreResult:
    total_score: float                 # 0-100, higher = more complex / riskier
    risk_label: str
    risk_color: str
    contributions: Dict[str, float]    # per-metric weighted contribution (0-100 scale)
    weights_used: Dict[str, float]


def _normalize(value: float, lo: float, hi: float) -> float:
    """Clamp+scale a raw metric value into 0-1 given expected operating range."""
    if hi == lo:
        return 0.0
    v = (value - lo) / (hi - lo)
    return max(0.0, min(1.0, v))


def score_plan(plan_features: Dict, weights: Dict[str, float] = None) -> ComplexityScoreResult:
    weights = weights or DEFAULT_WEIGHTS

    # Normalize each raw metric into a 0-1 "riskiness" using empirically
    # reasonable operating ranges for IMRT/VMAT plans.
    mcs = plan_features.get("mean_mcs", 0.5)
    mcs_inv_risk = 1.0 - _normalize(mcs, 0.1, 0.8)  # low MCS = high risk

    sas = plan_features.get("mean_small_aperture_score", 0.0)
    sas_risk = _normalize(sas, 0.0, 0.6)

    lt = plan_features.get("mean_leaf_travel_mm", 0.0)
    lt_risk = _normalize(lt, 0.0, 15.0)

    em = plan_features.get("mean_edge_metric", 0.0)
    em_risk = _normalize(em, 0.0, 3.0)

    mu_cp = plan_features.get("mean_mu_per_cp", 5.0)
    mu_cp_risk = 1.0 - _normalize(mu_cp, 0.5, 6.0)  # very low MU/CP = risk

    gsv = plan_features.get("mean_gantry_speed_variability", 0.0)
    gsv_risk = _normalize(gsv, 0.0, 1.0)

    raw_risks = {
        "mcs_inv": mcs_inv_risk,
        "small_aperture": sas_risk,
        "leaf_travel": lt_risk,
        "edge_metric": em_risk,
        "mu_per_cp": mu_cp_risk,
        "gantry_speed_var": gsv_risk,
    }

    contributions = {k: raw_risks[k] * weights.get(k, 0.0) * 100 for k in raw_risks}
    total_score = float(sum(contributions.values()))
    total_score = max(0.0, min(100.0, total_score))

    label, color = "Low", "#2ecc71"
    for lo, hi, lab, col in RISK_BANDS:
        if lo <= total_score < hi:
            label, color = lab, col
            break

    return ComplexityScoreResult(
        total_score=round(total_score, 1),
        risk_label=label,
        risk_color=color,
        contributions={k: round(v, 2) for k, v in contributions.items()},
        weights_used=weights,
    )
