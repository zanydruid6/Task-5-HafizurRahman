<div align="center">

# ☀️ Plan Complexity Score

**A QA-risk decision-support tool for radiotherapy treatment planning**

Analyzes MLC leaf sequences, beam modulation, and MU to generate a transparent complexity score and a predicted gamma pass rate — so physicists know which plans need the most rigorous pre-treatment QA.

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-functional_prototype-orange)](#honest-limitations)

</div>

---

## Why this exists

Not every plan carries the same risk of failing pre-treatment QA. Highly modulated plans with small apertures and jagged MLC sequences tend to fail gamma analysis more often than simple ones. This tool parses a plan's DICOM RTPLAN, computes published MLC complexity metrics, and combines them into:

1. a transparent, editable **rule-based Complexity Score (0–100)**
2. a **regression prediction of gamma pass rate** with an uncertainty band

so physics time goes to the plans that need it most.

## ⚠️ Honest limitations

**This does not achieve, and does not claim, 100% accuracy** — no published complexity → gamma-pass-rate model does (typical reported R² is 0.3–0.7, since pass rate also depends on machine and detector, not just plan features).

- Ships with a regression model trained on **synthetic demo data**, clearly labeled wherever it appears.
- Reports its **own honest R² and MAE** — nothing inflated.
- Only becomes clinically meaningful after you retrain it on **your institution's real QA history** (see below).
- A **triage aid**, not a replacement for measurement-based QA or a sole basis for a treatment go/no-go decision.

The individual metrics (MCS, LSV, AAV) are established, peer-reviewed. What's new here is the integrated, retrainable, interpretable app — not the underlying idea.

## ✨ Features

- **Analyze Plan** — load a DICOM RTPLAN (or a demo plan), see the complexity score, predicted gamma pass rate, what's driving it, and a scrubbable MLC aperture viewer.
- **Batch QA Triage** — rank a folder of plans by predicted risk.
- **Train on My Data** — import your own plans + measured pass rates and retrain, with cross-validated metrics reported back.
- **Methodology tab** — documents every metric's source and the tool's limitations in-app.

## 📦 Installation

```bash
git clone https://github.com/<your-username>/plan-complexity-score.git
cd plan-complexity-score
pip install -r requirements.txt
python main.py
```

Requires Python 3.9+. First launch bootstraps a demo model (a few seconds, one-time).

## 🚀 Quick start

1. `python main.py`
2. Click **"⚡ Load Demo Plan"** — works immediately, no DICOM needed.
3. Click **"⬆ Load DICOM RTPLAN"** to analyze a real plan from your TPS.
4. Use **Batch QA Triage** on a folder of plans awaiting QA.
5. Use **Train on My Data** once you have real plans + measured pass rates.

## 🎓 Training on your own data

Compile a CSV with one row per plan (see `data/sample_training_data.csv` for the exact shape):

```
n_beams, total_mu, mean_mcs, mean_lsv, mean_aav, mean_leaf_travel_mm,
mean_small_aperture_score, mean_edge_metric, mean_plan_irregularity,
mean_mu_per_cp, mean_gantry_speed_variability, gamma_pass_rate
```

Feature columns can be read off the "Plan Summary" card after loading each historical plan, or computed in bulk via `core.complexity_metrics.compute_plan_complexity()`. `gamma_pass_rate` is your actual measured QA result. Aim for 50+ plans.

## 📁 Project structure

```
PlanComplexityScore/
├── main.py
├── requirements.txt
├── core/                # DICOM parsing, complexity metrics, scorer, ML model
├── gui/                 # CustomTkinter app, theme, widgets
├── data/                # sample training CSV
└── models/              # trained model cache
```

## 🔬 Methodology

| Metric | Source | Captures |
|---|---|---|
| MCS, LSV, AAV | McNiven et al., *Med Phys* 2010 | Modulation / leaf-sequence / aperture-area variability |
| Mean leaf travel, small aperture frequency, edge metric | Complexity literature | Leaf motion, small gaps, aperture jaggedness |
| MU per control point | Complexity literature | Dosimetric granularity |
| Gantry speed variability | VMAT-specific | Rotation-speed uniformity |

Rule-based weights (`core/rule_based_scorer.py`) are heuristic starting points — tune for your machine/detector. The regression model is a `GradientBoostingRegressor` evaluated with 80/20 hold-out + 5-fold CV, both reported in-app.
