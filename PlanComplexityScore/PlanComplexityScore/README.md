# Plan Complexity Score
### A QA-risk decision-support tool for radiotherapy treatment planning

Analyzes a treatment plan's MLC leaf sequences, beam modulation, and MU to
produce (1) a transparent, editable rule-based **Complexity Score (0–100)**
and (2) a machine-learning **predicted gamma pass rate**, so physicists can
triage which plans most need rigorous pre-treatment QA measurement.

![status](https://img.shields.io/badge/status-functional_prototype-blue)

---

## Read this before you trust any number it gives you

**This tool cannot achieve, and does not claim, 100% accuracy.** No
published complexity→gamma-pass-rate model does — reported R² values in the
literature typically fall in the 0.3–0.7 range, because gamma pass rate
depends on machine-specific delivery accuracy, detector characteristics, and
setup, not just plan features. This app:

- Ships with a regression model trained on **synthetic demo data**, clearly
  labeled as such everywhere it's shown (sidebar, prediction card,
  Methodology tab).
- Reports its own **honest hold-out R² and MAE** on the "Train on My Data"
  tab — it does not hide or inflate its own error.
- Becomes genuinely useful only after you retrain it on **your own
  institution's measured QA history** (see "Training on your own data" below).
- Is designed as a **triage aid**, not a replacement for measurement-based
  QA, and not a sole basis for a go/no-go treatment decision. Follow your
  institution's TG-218 (or local equivalent) policy.

On the "uniqueness" claim: individual complexity metrics (MCS, LSV, AAV) are
established, published metrics (McNiven et al., *Med Phys* 2010), and using
plan complexity to flag QA risk is an active, published research area. What
this tool adds is an **integrated, retrainable, interpretable desktop app**
combining a transparent rule-based score with a locally-trainable regression
model and batch triage — not a claim that the underlying idea has never been
studied before.

---

## Features

- **Analyze Plan** — load a DICOM RTPLAN file (or a synthetic demo plan),
  see the composite complexity score, predicted gamma pass rate with
  uncertainty, a breakdown of what's driving the score, and a live MLC
  aperture viewer you can scrub through control points.
- **Batch QA Triage** — point it at a folder of RTPLAN files and get a
  risk-ranked list, so physics time goes to the plans that need it most.
- **Train on My Data** — import a CSV of your own plans + measured gamma
  pass rates and retrain the regression model on real institutional data.
- **Methodology tab** — in-app documentation of every metric, its source,
  and the tool's limitations (same content as this README, condensed).

## Screenshots

The app uses a dark "Gotham" theme (near-black surfaces, cyan/steel
accents) with risk severity kept in distinct green/amber/orange/red so it's
never confused with UI chrome.

---

## Installation

```bash
pip install -r requirements.txt
python main.py
```

Requires Python 3.9+. Tested on Python 3.12.

First launch bootstraps a demo regression model (a few seconds, one-time —
cached to `models/`).

## Quick start

1. Launch the app (`python main.py`).
2. Click **"⚡ Load Demo Plan"** to see it work immediately with synthetic
   data — no DICOM file required.
3. Click **"⬆ Load DICOM RTPLAN"** to analyze a real plan exported from your
   TPS (Eclipse, RayStation, Monaco, etc. all export standard RTPLAN DICOM).
4. Use **Batch QA Triage** to rank a folder of plans awaiting QA.
5. Once you have a spreadsheet of past plans + their measured gamma pass
   rates, use **Train on My Data** to retrain on real numbers.

## Training on your own data

Export/compile a CSV with one row per historical plan, with these columns
(see `data/sample_training_data.csv` for a synthetic example of the exact
shape expected):

```
n_beams, total_mu, mean_mcs, mean_lsv, mean_aav, mean_leaf_travel_mm,
mean_small_aperture_score, mean_edge_metric, mean_plan_irregularity,
mean_mu_per_cp, mean_gantry_speed_variability, gamma_pass_rate
```

The complexity feature columns can be generated automatically by loading
each historical plan's DICOM into **Analyze Plan** (the values are shown in
the "Plan Summary" card) — or, for bulk conversion, call
`core.complexity_metrics.compute_plan_complexity()` directly in a script
against your archive of RTPLAN files. `gamma_pass_rate` should be your
actual measured QA result for that plan (e.g. from ArcCHECK, portal
dosimetry, or your TPS's QA module).

Aim for at least 50–100 plans for a meaningful retrain; more (and more
diverse in complexity) is better.

## Project structure

```
PlanComplexityScore/
├── main.py                      # entry point
├── requirements.txt
├── generate_sample_csv.py       # regenerates data/sample_training_data.csv
├── core/
│   ├── dicom_parser.py          # RTPLAN DICOM -> structured plan objects
│   ├── complexity_metrics.py    # MCS/LSV/AAV/leaf travel/etc. (published metrics)
│   ├── rule_based_scorer.py     # transparent weighted 0-100 score (P1)
│   ├── ml_predictor.py          # Gradient Boosting regressor (P2)
│   └── data_simulator.py        # synthetic plan + training data generator
├── gui/
│   ├── app.py                   # main CustomTkinter application
│   ├── theme.py                 # "Gotham" dark color palette / fonts
│   └── widgets.py                # gauge, contribution bars, aperture viewer
├── data/
│   └── sample_training_data.csv # synthetic example (NOT real clinical data)
└── models/                      # trained model cache (created on first run)
```

## Methodology summary

| Metric | Source | What it captures |
|---|---|---|
| MCS (Modulation Complexity Score) | McNiven et al., *Med Phys* 2010 | Overall aperture modulation, combining LSV × AAV |
| LSV (Leaf Sequence Variability) | McNiven et al., 2010 | How uniformly leaves move relative to the most active leaf |
| AAV (Aperture Area Variability) | McNiven et al., 2010 | Variation in open aperture area across control points |
| Mean leaf travel | General complexity literature | Average leaf motion per control point |
| Small aperture frequency | General complexity literature | Fraction of leaf gaps under a clinically small threshold |
| Edge metric / plan irregularity | General complexity literature | Aperture perimeter-to-area ratio ("jaggedness") |
| MU per control point | General complexity literature | Dosimetric granularity / potential for MLC positional noise |
| Gantry speed variability | VMAT-specific | Non-uniformity of gantry rotation speed across the arc |

Rule-based weights (`core/rule_based_scorer.py::DEFAULT_WEIGHTS`) are
heuristic starting points informed by the *direction* of published
correlations, not a validated clinical standard — tune them for your
machine/detector via the weights dictionary.

## License / disclaimer

Provided as-is for research, education, and QA-workflow triage support.
Not a regulated medical device. Not validated for clinical decision-making
without local calibration and physicist oversight.
