# ML-driven PVT-aware leakage estimation — 45nm LP, VDD 0.9 V, 8-bit parity checker

Everything here is regenerated from `../models/45nm_LP.pm` by running the scripts in order.
All random draws use fixed seeds from `config.py`.

## Setup

```bash
brew install ngspice                      # ngspice-47 used for all results (also reproduced with ngspice-42)
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run order

| Step | Script | Output |
|---|---|---|
| A1 | `01_generate_transistor_data.py` | `data/{nmos_on,nmos_off,pmos_on,pmos_off}.csv` (10,000 uniform rows each, the spec datasets), `data/<case>_boundary.csv` (5,000 extra near-rail rows each), `netlists/<case>.cir` |
| A1 | `02_data_check.py` | `results/kirchhoff_check.csv`, `figures/data_check_trends.png` |
| A2 | `03_train_models.py` (`evaluate` re-scores the saved models) | `results/model_comparison.csv`, `results/chosen_models.csv` (test median/p95, share under 1%, R² on raw currents and in the training space), `saved_models/*.joblib`, `figures/pred_vs_spice_*.png` |
| A2 | `03b_ensemble_mlp.py` (optional) | replaces each chosen MLP by a 5-seed ensemble if validation improves |
| B3 | `04_gate_spice.py` | `results/gate_spice.csv`, `results/corners.csv`, `netlists/gate_*.cir` |
| B4-5 | `05_gate_ml.py` (spec method: ML currents at the SPICE node voltages; `--standalone` for the no-SPICE extension, `--oracle` for the composition check; run `--oracle` once before the default run for `gate_components.csv`) | `results/gate_ml.csv`, `results/gate_results.csv`, `results/gate_components.csv`, `figures/gate_parity.png`; `results/gate_standalone.csv`, `results/gate_results_standalone.csv`, `figures/gate_parity_standalone.png` |
| C6 | `06_parity_spice.py` (re-simulates any non-converged point standalone; `repair` re-checks an existing file) | `results/parity_spice.csv`, `netlists/parity_checker.cir` |
| C7-8 | `07_parity_ml.py` | `results/parity_ml.csv`, `results/parity_results.csv`, `figures/parity_parity.png` |
| — | `08_error_analysis.py` | `figures/error_vs_corner.png`, `results/error_analysis.csv` |
| — | `09_gate_random_w.py` | `results/gate_random_w*.csv`, `figures/gate_parity_random_w.png` (gates at random per-transistor W) |
| — | `10_export_sample_database.py` (format only; no SPICE, no ML) | `data/sample_database/{nfet,pfet}_{on,off}[_nearrail].csv`: the transistor datasets in the column layout of the course slides' "Sample_Database for Single_4MOS" (round-trip checked against `data/*.csv`). The slide's last column, `leakage current`, is not defined there, so it is exported empty. |
| — | `11_leakage_equations.py` (format only; run after `05_gate_ml.py`) | `results/leakage_equations.md`: every gate and input pattern in the slides' per-device `Isub + Igate + Ibody` form, plus the component-sum-vs-SPICE check |
| — | `12_retrain_off_state.py` (`generate`, then `train nmos_off` and `train pmos_off`; the shipped OFF-state Is/Ig models come from this) | `data/*_off_extra.csv` (20,000 extra rows per OFF case), `saved_models_retrain/<case>.joblib` (copied over `saved_models/`), `results/retrain_<case>.csv`, `retrain_*.log` |

```bash
for s in 01_generate_transistor_data 02_data_check 03_train_models 03b_ensemble_mlp 04_gate_spice; do
  .venv/bin/python $s.py
done
.venv/bin/python 05_gate_ml.py --oracle
.venv/bin/python 05_gate_ml.py
.venv/bin/python 05_gate_ml.py --standalone
for s in 06_parity_spice 07_parity_ml 08_error_analysis 09_gate_random_w; do
  .venv/bin/python $s.py
done
```

Run times on a 10-core laptop: data ~5 min, training ~1 h + ensembles ~1 h (4 cases can run as parallel
processes, then `03_train_models.py summary`), gate SPICE ~1 min, parity SPICE ~20 min.

## Shared modules

- `config.py` — assignment, ranges, gate sizes, seeds, simulator options.
- `spice.py` — writes `netlists/45nm_LP_param.pm` (the model card with vth0/toxe/ndep/u0/xj
  turned into `.param`s), runs ngspice, parses `print` output.
- `sampling.py` — PVT/bias draws and the 200 shared corners.
- `gates.py`, `parity.py` — gate and circuit topologies (also used by the ML composition).
- `features.py`, `ml_models.py` — features, target transforms, model families.

## Conventions

- Currents are ngspice voltage-source currents `I(Vx)`: positive = current leaving the
  device terminal into the source (same convention as the course sample database).
- Gate/circuit leakage = current delivered by VDD + current delivered by inputs held at '1'.
  Inputs at '0' are not added: their gate-tunnelling current comes from VDD and is
  already counted there.
- Every MOSFET instance has `rgatemod=0 rbodymod=0` (see `config.py` for why).
- Training uses the uniform spec data plus the near-rail set; test errors are reported on
  each separately. `baseline_uniform_only/` keeps the models and results trained on the
  uniform data alone, for comparison.
- Features include a crude EKV channel-current estimate (`features.ekv_current`). For Id and Is
  the training also tries the target asinh(I / s), with a per-sample scale s from that estimate;
  it is chosen on validation like the asinh knee and removes the sign jump at Vds = 0
  (ON-state Id median error ~4% -> under 1%).
- `previous_ensemble/` keeps the models and result tables from before the EKV change.
- Gate ML prediction follows the course slides' intermediate-node approach (the spec method): the internal node and output
  voltages are the ones recorded in the gate SPICE run; the ML models give every
  transistor's currents at those voltages. These are the gate deliverables
  (`gate_results.csv`, `gate_parity.png`) and feed the parity checker.
- `--standalone` goes further and uses no SPICE data: every internal node (stack node
  NAND2 x / NOR2 y, output, n1) is solved from the ML currents by KCL. Outputs land
  ~5e-8 V off their rail, as in SPICE (median |ML - SPICE| 6 nV). Pinning them exactly on
  the rail puts each ON device at Vds = 0 exactly, which no training row has (`ekv_z`
  jumps there): gate mean error 1.07% that way, 0.89% with the solve.
- Gate ML leakage uses the Tellegen (power / VDD) form; the direct rail sum is also saved
  (`leak_ml_direct`) to show why it is not used: it is a near-cancellation at the ON
  devices and gives 13.6% median error at the SPICE node voltages (19.6% standalone).
- `gate_components.csv` (Isub = min(|Id|, |Is|) of OFF devices, Igate = sum |Ig|,
  Ibody = sum |Ib|) is a breakdown, not a second total: a current passing through two
  devices is counted in both. Its SPICE side comes from the `--oracle` run, i.e.
  single-transistor SPICE at the gate's SPICE node voltages, not a measured split.
