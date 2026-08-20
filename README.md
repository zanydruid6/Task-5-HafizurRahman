Here's the README content directly:

```markdown
<div align="center">

# ☀️ Plan Complexity Score

**A QA-risk decision-support tool for radiotherapy treatment planning**

Analyzes MLC leaf sequences, beam modulation, and MU to generate a
transparent complexity score and a predicted gamma pass rate — so
physicists know which plans need the most rigorous pre-treatment QA.

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](#license)
[![Status](https://img.shields.io/badge/status-functional_prototype-orange)](#-honest-limitations)
[![UI](https://img.shields.io/badge/UI-CustomTkinter-FFC72C)](#-installation)

</div>

---

## Table of Contents

- [Why this exists](#why-this-exists)
- [Honest limitations](#-honest-limitations)
- [Features](#-features)
- [Screenshots](#-screenshots)
- [Installation](#-installation)
- [Quick start](#-quick-start)
- [Training on your own data](#-training-on-your-own-data)
- [Project structure](#-project-structure)
- [Methodology](#-methodology)
- [Roadmap](#-roadmap)
- [Contributing](#-contributing)
- [License](#license)

---

## Why this exists

Pre-treatment IMRT/VMAT QA (gamma analysis) is time-consuming, and not
every plan carries the same risk of failing it. Highly modulated plans
with small apertures and jagged MLC sequences are, on average, more
likely to fail gamma criteria than simple, low-modulation plans. This
tool automates the correlation: it parses a plan's DICOM RTPLAN,
computes published MLC complexity metrics, and combines them into

1. a transparent, editable **rule-based Complexity Score (0–100)**, and
2. a **regression model prediction of gamma pass rate** with an
   uncertainty band,

so physics time can be prioritized toward the plans most likely to need
it.

## ⚠️ Honest limitations

**This tool does not achieve, and does not claim, 100% accuracy.** No
published complexity → gamma-pass-rate model does — reported R² values
in the literature typically fall in the 0.3–0.7 range, because gamma
pass rate also depends on machine-specific delivery accuracy, detector
characteristics, and setup that plan features alone can't capture.

- The bundled regression model ships **trained on synthetic demo data**,
  clearly labeled everywhere it appears (sidebar, prediction card,
  Methodology tab).
- It reports its **own honest hold-out R² and MAE** — nothing is hidden
  or inflated.
- It becomes genuinely clinically useful only after you retrain it on
  **your institution's real measured QA history** — see
  [Training on your own data](#-training-on-your-own-data).
- This is a **triage aid**, not a replacement for measurement-based QA,
  and not a sole basis for a go/no-go treatment decision. Follow your
  institution's TG-218 (or local equivalent) policy.

Individual complexity metrics used here (MCS, LSV, AAV) are established,
peer-reviewed metrics, and complexity-based QA prediction is an active
published research area. What this project adds is an **integrated,
retrainable, interpretable desktop app** — not a claim that the
underlying idea is unprecedented.

## ✨ Features

| | |
|---|---|
| 🧮 **Analyze Plan** | Load a DICOM RTPLAN (or a synthetic demo plan) and see the composite complexity score, predicted gamma pass rate + uncertainty, a breakdown of what's driving the score, and a live MLC aperture viewer scrubbable by control point. |
| 📋 **Batch QA Triage** | Point it at a folder of RTPLAN files and get a risk-ranked list — physics time goes to the plans that need it most. |
| 🎓 **Train on My Data** | Import a CSV of your own plans + measured gamma pass rates and retrain the regression model on real institutional data, with full cross-validated metrics reported back. |
| 📖 **Methodology tab** | In-app documentation of every metric, its published source, and the tool's limitations. |
| 🎨 **Modern UI** | Clean "Sunlight" light theme — white cards, warm off-white background, golden-yellow accents — built with CustomTkinter. |

## 📸 Screenshots

<div align="center">
<em>Add screenshots here — e.g. <code>docs/screenshot-analyze.png</code>, <code>docs/screenshot-batch.png</code></em>
</div>

```md
![Analyze Plan](docs/screenshot-analyze.png)
![Batch QA Triage](docs/screenshot-batch.png)
```

## 📦 Installation

```bash
git clone https://github.com/<your-username>/plan-complexity-score.git
cd plan-complexity-score
pip install -r requirements.txt
python main.py
```

Requires **Python 3.9+**. Tested on Python 3.12.

First launch bootstraps a demo regression model (a few seconds, one-time
— cached to `models/`).

## 🚀 Quick start

1. Launch the app: `python main.py`
2. Click **"⚡ Load Demo Plan"** to see it work immediately with
   synthetic data — no DICOM file required.
3. Click **"⬆ Load DICOM RTPLAN"** to analyze a real plan exported from
   your TPS (Eclipse, RayStation, Monaco, etc. all export standard
   RTPLAN DICOM).
4. Use **Batch QA Triage** to rank a folder of plans awaiting QA.
5. Once you have a spreadsheet of past plans + their measured gamma
   pass rates, use **Train on My Data** to retrain on real numbers.

## 🎓 Training on your own data

Compile a CSV with one row per historical plan (see
`data/sample_training_data.csv` for the exact shape expected):

```
n_beams, total_mu, mean_mcs, mean_lsv, mean_aav, mean_leaf_travel_mm,
mean_small_aperture_score, mean_edge_metric, mean_plan_irregularity,
mean_mu_per_cp, mean_gantry_speed_variability, gamma_pass_rate
```

The complexity feature columns can be read off the "Plan Summary" card
after loading each historical plan in **Analyze Plan** — or, for bulk
conversion, call `core.complexity_metrics.compute_plan_complexity()`
directly against your archive of RTPLAN files. `gamma_pass_rate` should
be your actual measured QA result (e.g. from ArcCHECK, portal
dosimetry, or your TPS's QA module).

Aim for at least 50–100 plans for a meaningful retrain; more (and more
diverse in complexity) is better.

## 📁 Project structure

```
PlanComplexityScore/
├── main.py                      # entry point
├── requirements.txt
├── generate_sample_csv.py       # regenerates data/sample_training_data.csv
├── core/
│   ├── dicom_parser.py          # RTPLAN DICOM -> structured plan objects
│   ├── complexity_metrics.py    # MCS / LSV / AAV / leaf travel / etc.
│   ├── rule_based_scorer.py     # transparent weighted 0-100 score
│   ├── ml_predictor.py          # Gradient Boosting regressor
│   └── data_simulator.py        # synthetic plan + training data generator
├── gui/
│   ├── app.py                   # main CustomTkinter application
│   ├── theme.py                 # "Sunlight" yellow/white color palette
│   └── widgets.py               # gauge, contribution bars, aperture viewer
├── data/
│   └── sample_training_data.csv # synthetic example (NOT real clinical data)
└── models/                      # trained model cache (created on first run)
```

## 🔬 Methodology

| Metric | Source | What it captures |
|---|---|---|
| **MCS** (Modulation Complexity Score) | McNiven et al., *Med Phys* 2010 | Overall aperture modulation (LSV × AAV) |
| **LSV** (Leaf Sequence Variability) | McNiven et al., 2010 | How uniformly leaves move relative to the most active leaf |
| **AAV** (Aperture Area Variability) | McNiven et al., 2010 | Variation in open aperture area across control points |
| Mean leaf travel | Complexity literature | Average leaf motion per control point |
| Small aperture frequency | Complexity literature | Fraction of leaf gaps under a clinically small threshold |
| Edge metric / plan irregularity | Complexity literature | Aperture perimeter-to-area ratio ("jaggedness") |
| MU per control point | Complexity literature | Dosimetric granularity / potential MLC positional noise |
| Gantry speed variability | VMAT-specific | Non-uniformity of gantry rotation speed across the arc |

Rule-based weights (`core/rule_based_scorer.py::DEFAULT_WEIGHTS`) are
heuristic starting points informed by the *direction* of published
correlations, not a validated clinical standard — tune them for your
machine/detector.

The regression layer is a `GradientBoostingRegressor` (scikit-learn)
trained on the 11 complexity features above, evaluated with an 80/20
hold-out split plus 5-fold cross-validation, both reported in-app.

## 🗺️ Roadmap

- [ ] Export batch triage results to CSV/PDF report
- [ ] Support additional TPS-specific RTPLAN quirks (Tomotherapy, CyberKnife)
- [ ] Per-machine/detector weight presets
- [ ] Optional REST API mode for integration with a QA tracking system

## 🤝 Contributing

Issues and pull requests are welcome. If you retrain this on real
institutional data and get meaningfully different results, a writeup
of what worked (and what didn't) would be genuinely useful to others —
please open an issue to share.

## License

Provided as-is for research, education, and QA-workflow triage support
under the [MIT License](LICENSE). **Not a regulated medical device.**
Not validated for clinical decision-making without local calibration
and physicist oversight.
```
