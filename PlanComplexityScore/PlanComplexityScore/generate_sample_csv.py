"""
generate_sample_csv.py
------------------------
One-off helper: writes data/sample_training_data.csv, a synthetic example
of the CSV format expected by the "Train on My Data" tab. Real institutional
data should have the SAME COLUMNS, but gamma_pass_rate values coming from
your actual measured QA results (e.g. exported from your ArcCHECK / portal
dosimetry / SunNuclear system), not simulated ones.

Run: python generate_sample_csv.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.data_simulator import generate_training_dataset

if __name__ == "__main__":
    df = generate_training_dataset(n_samples=150, seed=7)
    out_path = os.path.join("data", "sample_training_data.csv")
    df.drop(columns=[c for c in df.columns if c not in
             ["n_beams","total_mu","mean_mcs","mean_lsv","mean_aav",
              "mean_leaf_travel_mm","mean_small_aperture_score","mean_edge_metric",
              "mean_plan_irregularity","mean_mu_per_cp","mean_gantry_speed_variability",
              "gamma_pass_rate"]], inplace=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
