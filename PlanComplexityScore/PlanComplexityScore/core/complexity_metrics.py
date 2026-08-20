"""
complexity_metrics.py
----------------------
Computes per-beam and per-plan complexity metrics from MLC leaf sequences.

Metrics implemented (all published, peer-reviewed definitions — this module
does not invent new physics, it operationalizes known ones so they can feed
a decision-support score):

    LSV  - Leaf Sequence Variability          (McNiven et al., Med Phys 2010)
    AAV  - Aperture Area Variability          (McNiven et al., Med Phys 2010)
    MCS  - Modulation Complexity Score = LSV x AAV   (McNiven et al.)
    LT   - Mean Leaf Travel per control point
    SAS  - Small Aperture Score (fraction of leaf pairs with gap < threshold)
    EM   - Edge Metric (aperture perimeter / area, "jaggedness")
    PI   - Plan Irregularity (mean aperture perimeter-to-area ratio, weighted)
    MU_CP- MU per control point (higher => more modulation "bursts")
    GSV  - Gantry Speed Variability (VMAT only, proxy from angle deltas)

These are combined downstream by rule_based_scorer.py and used as regression
features in ml_predictor.py.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, asdict
from typing import Dict
from .dicom_parser import RTPlan, Beam


SMALL_APERTURE_THRESHOLD_MM = 20.0  # leaf gap considered "small"


def _leaf_gaps(leaf_positions: np.ndarray) -> np.ndarray:
    """Gap (mm) between bank A and bank B for each leaf pair."""
    return np.abs(leaf_positions[:, 1] - leaf_positions[:, 0])


def _aperture_area(leaf_positions: np.ndarray, boundaries: np.ndarray) -> float:
    if boundaries is None or len(boundaries) < 2 or leaf_positions is None:
        return 0.0
    widths = np.diff(boundaries)
    gaps = _leaf_gaps(leaf_positions)
    n = min(len(widths), len(gaps))
    return float(np.sum(widths[:n] * gaps[:n]))


def _aperture_perimeter(leaf_positions: np.ndarray, boundaries: np.ndarray) -> float:
    """Approximate perimeter of the (possibly irregular) aperture formed by leaves."""
    if boundaries is None or len(boundaries) < 2 or leaf_positions is None:
        return 0.0
    widths = np.diff(boundaries)
    gaps = _leaf_gaps(leaf_positions)
    n = min(len(widths), len(gaps))
    # top/bottom edges (open sides between leaves) + left/right of each leaf
    perim = float(np.sum(gaps[:n]) * 2)  # left+right edges per leaf pair
    # jaggedness contribution from adjacent leaf offset differences
    if n > 1:
        bank_a = leaf_positions[:n, 0]
        bank_b = leaf_positions[:n, 1]
        perim += float(np.sum(np.abs(np.diff(bank_a))) + np.sum(np.abs(np.diff(bank_b))))
    return perim


@dataclass
class BeamComplexity:
    beam_name: str
    technique: str
    beam_mu: float
    lsv: float
    aav: float
    mcs: float
    mean_leaf_travel_mm: float
    small_aperture_score: float
    edge_metric: float
    plan_irregularity: float
    mu_per_cp: float
    gantry_speed_variability: float
    n_control_points: int

    def as_dict(self) -> Dict:
        return asdict(self)


def _lsv(leaf_positions_by_cp, boundaries) -> float:
    """
    Leaf Sequence Variability: measures how uniformly leaves move relative to
    the leaf with the greatest range of motion, averaged bank-to-bank.
    Range in [0, 1], 1 = maximally variable (complex), 0 = leaves move in lockstep.
    """
    if len(leaf_positions_by_cp) < 2:
        return 0.0
    positions = np.array(leaf_positions_by_cp)  # (n_cp, n_pairs, 2)
    n_cp, n_pairs, _ = positions.shape
    lsv_values = []
    for cp in range(n_cp - 1):
        for bank in range(2):
            leaf_pos = positions[cp, :, bank]
            next_pos = positions[cp + 1, :, bank]
            deltas = np.abs(next_pos - leaf_pos)
            max_delta = np.max(deltas) if np.max(deltas) > 0 else 1e-6
            n = len(deltas)
            if n < 2:
                continue
            term = (n * max_delta - np.sum(np.abs(np.diff(deltas)))) / (n * max_delta)
            lsv_values.append(max(0.0, min(1.0, term)))
    return float(np.mean(lsv_values)) if lsv_values else 0.0


def _aav(leaf_positions_by_cp, boundaries) -> float:
    """
    Aperture Area Variability: ratio of each control point's open area to the
    maximum possible open area defined by the widest leaf pair extent.
    """
    if boundaries is None or len(boundaries) < 2:
        return 0.0
    areas = [_aperture_area(lp, boundaries) for lp in leaf_positions_by_cp]
    if not areas or max(areas) == 0:
        return 0.0
    max_area = max(areas)
    return float(np.mean([a / max_area for a in areas]))


def compute_beam_complexity(beam: Beam) -> BeamComplexity:
    cps = beam.control_points
    leaf_positions_by_cp = [cp.leaf_positions for cp in cps if cp.leaf_positions is not None]
    boundaries = beam.leaf_boundaries

    lsv = _lsv(leaf_positions_by_cp, boundaries)
    aav = _aav(leaf_positions_by_cp, boundaries)
    mcs = lsv * aav

    # mean leaf travel between consecutive control points
    travels = []
    for i in range(len(leaf_positions_by_cp) - 1):
        a, b = leaf_positions_by_cp[i], leaf_positions_by_cp[i + 1]
        n = min(len(a), len(b))
        travels.append(np.mean(np.abs(b[:n] - a[:n])))
    mean_leaf_travel = float(np.mean(travels)) if travels else 0.0

    # small aperture score: fraction of leaf-pairs across all CPs under threshold
    small_frac = []
    for lp in leaf_positions_by_cp:
        gaps = _leaf_gaps(lp)
        if len(gaps):
            small_frac.append(np.mean(gaps < SMALL_APERTURE_THRESHOLD_MM))
    sas = float(np.mean(small_frac)) if small_frac else 0.0

    # edge metric: perimeter / area averaged over control points (jaggedness)
    edge_vals = []
    for lp in leaf_positions_by_cp:
        area = _aperture_area(lp, boundaries)
        perim = _aperture_perimeter(lp, boundaries)
        if area > 1e-3:
            edge_vals.append(perim / area)
    edge_metric = float(np.mean(edge_vals)) if edge_vals else 0.0

    # plan irregularity: weighted variant of edge metric (normalized 0-1 via tanh squashing)
    plan_irregularity = float(np.tanh(edge_metric / 5.0)) if edge_vals else 0.0

    mu_per_cp = beam.beam_mu / max(beam.n_control_points, 1)

    # gantry speed variability (VMAT only) - std of gantry angle deltas
    angles = [cp.gantry_angle for cp in cps]
    if len(angles) > 2:
        deltas = np.abs(np.diff(angles))
        deltas = np.where(deltas > 180, 360 - deltas, deltas)  # wraparound fix
        gsv = float(np.std(deltas) / (np.mean(deltas) + 1e-6))
    else:
        gsv = 0.0

    return BeamComplexity(
        beam_name=beam.beam_name,
        technique=beam.technique,
        beam_mu=beam.beam_mu,
        lsv=lsv, aav=aav, mcs=mcs,
        mean_leaf_travel_mm=mean_leaf_travel,
        small_aperture_score=sas,
        edge_metric=edge_metric,
        plan_irregularity=plan_irregularity,
        mu_per_cp=mu_per_cp,
        gantry_speed_variability=gsv,
        n_control_points=beam.n_control_points,
    )


def compute_plan_complexity(plan: RTPlan) -> Dict:
    """Aggregate beam-level metrics (MU-weighted) into plan-level features."""
    beam_metrics = [compute_beam_complexity(b) for b in plan.beams]
    if not beam_metrics:
        raise ValueError("Plan has no usable beams.")

    total_mu = sum(bm.beam_mu for bm in beam_metrics) or 1.0
    weights = [bm.beam_mu / total_mu for bm in beam_metrics]

    def wavg(attr):
        return float(np.sum([getattr(bm, attr) * w for bm, w in zip(beam_metrics, weights)]))

    plan_features = {
        "plan_label": plan.plan_label,
        "n_beams": len(beam_metrics),
        "total_mu": total_mu,
        "mean_mcs": wavg("mcs"),
        "mean_lsv": wavg("lsv"),
        "mean_aav": wavg("aav"),
        "mean_leaf_travel_mm": wavg("mean_leaf_travel_mm"),
        "mean_small_aperture_score": wavg("small_aperture_score"),
        "mean_edge_metric": wavg("edge_metric"),
        "mean_plan_irregularity": wavg("plan_irregularity"),
        "mean_mu_per_cp": wavg("mu_per_cp"),
        "mean_gantry_speed_variability": wavg("gantry_speed_variability"),
        "beam_details": [bm.as_dict() for bm in beam_metrics],
    }
    return plan_features
