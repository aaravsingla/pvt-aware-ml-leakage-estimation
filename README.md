# ML-driven PVT-aware leakage estimation (45nm LP, 8-bit parity checker)

45nm LP (PTM BSIM4), VDD 0.9 V, test circuit = 8-bit parity checker (8 data + 1 parity bit).

## Layout
- `models/45nm_LP.pm`: transistor model card (the code reads it from here; keep this folder next to `leakage_ml/`).
- `leakage_ml/`: all code; `leakage_ml/README.md` has the run order and conventions.
  - `data/`: transistor datasets (the 4 spec CSVs, 4 near-rail extras, and the 2 OFF-state retrain sets `*_off_extra.csv`)
  - `netlists/`: example SPICE netlists
  - `saved_models/`: final models (5-seed MLP ensembles, all 4 cases; OFF-state Ig and Is retrained with extra data by `12_retrain_off_state.py`)
  - `results/`: all tables and logs; `figures/`: all plots
  - `previous_ensemble/`, `saved_models_single_mlp/`, `baseline_uniform_only/`: result tables of earlier
    versions, for before/after comparison (their models are left out: they use an older feature set)
- `PVT_Aware_ML_Leakage_Report.pdf`: the report.
- Extras (slide-format exports):
  - `leakage_ml/data/sample_database/`: the transistor datasets in the slides' Sample_Database column layout
    (`10_export_sample_database.py`; the undefined `leakage current` column is left empty).
  - `leakage_ml/results/leakage_equations.md`: the slides' per-device `Isub + Igate + Ibody` form for every gate
    and input pattern, with a component-sum-vs-SPICE check (`11_leakage_equations.py`).

## Headline results (final models)

Transistor level, test set (uniform spec data), median relative error / raw R²:

| Case | Id | Ig | Is | Ib |
|---|---|---|---|---|
| NMOS ON  | 0.51% / 1.000 | 1.02% / 1.000 | 0.62% / 1.000 | 0.53% / 1.000 |
| NMOS OFF | 0.17% / 1.000 | 2.64% / 0.994 | 3.14% / 0.998 | 0.77% / 0.990 |
| PMOS ON  | 0.50% / 1.000 | 1.02% / 1.000 | 0.53% / 1.000 | 0.53% / 1.000 |
| PMOS OFF | 0.16% / 1.000 | 2.90% / 0.997 | 2.53% / 0.998 | 0.76% / 0.997 |

Still above 1%: OFF-state Ig and Is (2.5-3.1% median; tiny currents, and Is is not used by the gate composition) and, marginally, ON-state Ig (1.02%).
Near-rail test set and p95 errors: `results/chosen_models.csv`.

Gate and circuit level (|ML/SPICE - 1|):

| Level | Median | Mean | p95 | Max |
|---|---|---|---|---|
| Gates, spec method (18 cases x 200 corners) | 0.57% | 0.81% | 2.4% | 5.4% |
| Parity checker, spec method (102,400 points) | 0.45% | 0.72% | 2.2% | 3.5% |
| Gates, standalone ML (no SPICE input, extension) | 0.58% | 0.89% | 2.7% | 32% (NOR2 '11', hot corners) |
| Parity checker from standalone gates | 0.42% | 0.72% | 2.4% | 3.6% |
| Gates at random per-transistor W (432 cases), spec / standalone | 0.47 / 0.52% | 0.70 / 0.76% | 2.1 / 2.2% | 3.4 / 4.8% |

Spec method (the course slides' intermediate-node approach): the gate's internal node and output voltages are
the ones recorded in its SPICE run; the ML models give each transistor's currents there.
These are the gate deliverables (`results/gate_results.csv`, `figures/gate_parity.png`) and
feed the parity checker.

Standalone extension (`05_gate_ml.py --standalone`): no SPICE data at all; every internal
node (stack node, output, n1) is solved from the ML currents by KCL. Outputs land ~5e-8 V
off their rail, matching SPICE to ~6 nV (median). Its outliers (4 of 3,600 rows above 10%)
are NOR2 '11' at >115 °C: the stack node y sits 41-48 mV below VDD in SPICE and the ML
solve places it 6-14 mV too high; the leakage there is very sensitive to it.

## Quick verification (no retraining, ~5 min)
```bash
brew install ngspice
cd leakage_ml
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python 03_train_models.py evaluate   # transistor test metrics from saved models
.venv/bin/python 05_gate_ml.py                 # gate results (spec method)
.venv/bin/python 05_gate_ml.py --standalone    # gate results (standalone extension, ~3 min)
.venv/bin/python 07_parity_ml.py               # parity-checker results (both)
.venv/bin/python 09_gate_random_w.py           # random-W gate check (runs SPICE, ~2 min)
```
Full regeneration from scratch: run the scripts in the order in `leakage_ml/README.md` (~3 h).
