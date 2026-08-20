"""
dicom_parser.py
----------------
Parses DICOM RT Plan (RTPLAN) files and extracts the geometric / dosimetric
data needed to compute plan complexity metrics:

    * MLC leaf boundary + leaf-pair positions per control point, per beam
    * Cumulative meterset (MU) weight per control point
    * Gantry angle, jaw (X/Y) positions
    * Beam-level MU (from matching RT Beams / fraction group if present)

If no real RTPLAN is available, `SyntheticPlanFactory` (see data_simulator.py)
produces objects with an identical interface, so the rest of the pipeline
never needs to know whether it is looking at a real or simulated plan.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False


@dataclass
class ControlPoint:
    index: int
    gantry_angle: float
    cumulative_meterset_weight: float          # 0.0 - 1.0
    leaf_positions: np.ndarray                  # shape (n_pairs, 2) -> [bankA, bankB] in mm
    jaw_x: Optional[List[float]] = None
    jaw_y: Optional[List[float]] = None


@dataclass
class Beam:
    beam_number: int
    beam_name: str
    beam_mu: float
    technique: str                               # "IMRT", "VMAT", "3DCRT"
    leaf_boundaries: np.ndarray                  # shape (n_pairs+1,) mm, pair edges
    control_points: List[ControlPoint] = field(default_factory=list)

    @property
    def n_control_points(self):
        return len(self.control_points)


@dataclass
class RTPlan:
    plan_label: str
    patient_id: str
    beams: List[Beam] = field(default_factory=list)

    @property
    def total_mu(self):
        return sum(b.beam_mu for b in self.beams)


class RTPlanParser:
    """Reads a DICOM RTPLAN file into an RTPlan object."""

    def __init__(self, filepath: str):
        if not PYDICOM_AVAILABLE:
            raise RuntimeError("pydicom is required to read DICOM files.")
        self.filepath = filepath
        self.ds = pydicom.dcmread(filepath, force=True)

    def parse(self) -> RTPlan:
        ds = self.ds
        if ds.Modality not in ("RTPLAN",):
            raise ValueError(f"File modality is '{ds.Modality}', expected RTPLAN.")

        plan_label = getattr(ds, "RTPlanLabel", "UnnamedPlan")
        patient_id = getattr(ds, "PatientID", "Unknown")

        # map beam number -> planned MU from FractionGroupSequence
        beam_mu_map = {}
        for fg in getattr(ds, "FractionGroupSequence", []):
            for ref_beam in getattr(fg, "ReferencedBeamSequence", []):
                bn = ref_beam.ReferencedBeamNumber
                mu = float(getattr(ref_beam, "BeamMeterset", 0.0))
                beam_mu_map[bn] = mu

        beams = []
        for beam_ds in getattr(ds, "BeamSequence", []):
            if beam_ds.get("TreatmentDeliveryType", "TREATMENT") != "TREATMENT":
                continue
            if beam_ds.get("MLCX", None) is None:
                pass  # some datasets don't set this flag; keep going

            leaf_boundaries = None
            for dev in getattr(beam_ds, "BeamLimitingDeviceSequence", []):
                if "MLC" in getattr(dev, "RTBeamLimitingDeviceType", ""):
                    leaf_boundaries = np.array(dev.LeafPositionBoundaries, dtype=float)

            technique = str(getattr(beam_ds, "BeamType", "STATIC"))
            control_points = []
            cp_seq = getattr(beam_ds, "ControlPointSequence", [])

            last_leaf_positions = None
            last_jaw_x, last_jaw_y = None, None
            gantry_angle = 0.0

            for i, cp in enumerate(cp_seq):
                if hasattr(cp, "GantryAngle"):
                    gantry_angle = float(cp.GantryAngle)

                leaf_positions = last_leaf_positions
                jaw_x, jaw_y = last_jaw_x, last_jaw_y

                for dev_pos in getattr(cp, "BeamLimitingDevicePositionSequence", []):
                    dtype = getattr(dev_pos, "RTBeamLimitingDeviceType", "")
                    positions = np.array(dev_pos.LeafJawPositions, dtype=float)
                    if "MLC" in dtype:
                        half = len(positions) // 2
                        bank_a = positions[:half]
                        bank_b = positions[half:]
                        leaf_positions = np.stack([bank_a, bank_b], axis=1)
                    elif dtype in ("ASYMX", "X"):
                        jaw_x = positions.tolist()
                    elif dtype in ("ASYMY", "Y"):
                        jaw_y = positions.tolist()

                last_leaf_positions = leaf_positions
                last_jaw_x, last_jaw_y = jaw_x, jaw_y

                cmw = float(getattr(cp, "CumulativeMetersetWeight", i / max(len(cp_seq) - 1, 1)))
                control_points.append(ControlPoint(
                    index=i,
                    gantry_angle=gantry_angle,
                    cumulative_meterset_weight=cmw,
                    leaf_positions=leaf_positions if leaf_positions is not None else np.zeros((1, 2)),
                    jaw_x=jaw_x, jaw_y=jaw_y,
                ))

            beam_number = int(getattr(beam_ds, "BeamNumber", len(beams) + 1))
            beams.append(Beam(
                beam_number=beam_number,
                beam_name=str(getattr(beam_ds, "BeamName", f"Beam {beam_number}")),
                beam_mu=beam_mu_map.get(beam_number, 0.0),
                technique="VMAT" if technique == "DYNAMIC" else ("IMRT" if len(cp_seq) > 2 else "3DCRT"),
                leaf_boundaries=leaf_boundaries if leaf_boundaries is not None else np.array([]),
                control_points=control_points,
            ))

        return RTPlan(plan_label=plan_label, patient_id=patient_id, beams=beams)
