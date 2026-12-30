"""Part A, step 2: train and compare 4 model families per case, pick the best on
validation, report it on test, save it.

Each "model" of a case is a bundle of 4 regressors (one per terminal current),
all trained on transformed targets (see features.TargetTransform).

Data: the uniform spec dataset (data/<case>.csv) plus the near-rail set
(data/<case>_boundary.csv), each split 70/15/15 with the fixed seed. Training uses both
training parts, model selection both validation parts; test errors are reported
separately on the uniform test split (spec) and the near-rail test split.

Usage: 03_train_models.py [case ...] [kind ...]   (default: all cases, all kinds)
       03_train_models.py evaluate [case ...]       (re-score the saved models)
Cases can run as separate processes; `03_train_models.py summary` merges them.

Outputs
  results/model_comparison.csv   validation R2 / median / p95 error, 4 types x 4 cases
  results/chosen_models.csv      test-set errors of the chosen model per case
  saved_models/<case>.joblib     chosen model bundle
  figures/pred_vs_spice_<case>.png
"""
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import config as C
import features as F
from ml_models import KINDS, CaseModel


def metrics(model, Y, df):
    P = model.predict_df(df)
    out = {}
    for t in F.TARGETS:
        z_true = model.tf[t].fwd(Y[t], df)
        z_pred = model.tf[t].fwd(P[t], df)
        e = F.rel_err(P[t].to_numpy(), Y[t].to_numpy())
        out[f"{t}_r2"] = r2_score(z_true, z_pred)              # in the (log/asinh) training space
        out[f"{t}_r2_raw"] = r2_score(Y[t], P[t])               # on the currents themselves
        out[f"{t}_med"] = np.median(e)
        out[f"{t}_p95"] = np.percentile(e, 95)
        out[f"{t}_under1pct"] = np.mean(e < 0.01)
        out[f"{t}_transform"] = model.tf[t].describe()
    out["mean_med"] = np.mean([out[f"{t}_med"] for t in F.TARGETS])
    out["mean_p95"] = np.mean([out[f"{t}_p95"] for t in F.TARGETS])
    return out, P


def parity_plot(case, Y, P):
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, t in zip(axes, F.TARGETS):
        y, p = np.abs(Y[t].to_numpy()), np.abs(P[t].to_numpy())
        ax.scatter(y, p, s=4, alpha=0.4, color="#2a6fdb", rasterized=True)
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        ax.plot([lo, hi], [lo, hi], color="#444", lw=1)
        ax.set(xscale="log", yscale="log", xlabel=f"SPICE |{t}| (A)", ylabel=f"ML |{t}| (A)",
               title=f"{case}: {t}")
        ax.grid(alpha=0.3, which="both")
    fig.suptitle(f"{case}: chosen model on the test set", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"pred_vs_spice_{case}.png", dpi=140)
    plt.close(fig)


def split_both(case):
    """(train, val, test_uniform, test_boundary) dataframes."""
    parts = []
    for boundary in (False, True):
        df = F.load_case(case, boundary)
        parts.append([df.iloc[i] for i in F.split_indices(len(df))])
    (tr_u, va_u, te_u), (tr_b, va_b, te_b) = parts
    return (pd.concat([tr_u, tr_b], ignore_index=True), pd.concat([va_u, va_b], ignore_index=True),
            te_u.reset_index(drop=True), te_b.reset_index(drop=True))


def train_case(case, kinds):
    tr, va, _, _ = split_both(case)
    comp, best = [], None
    for kind in kinds:
        t0 = time.time()
        m = CaseModel(kind).fit(tr, va)
        met, _ = metrics(m, va[F.TARGETS], va)
        comp.append({"case": case, "model": kind, **met, "fit_s": time.time() - t0})
        print(f"{case:9s} {kind:12s} val mean-median err {met['mean_med']:.3%}  "
              f"mean-p95 {met['mean_p95']:.3%}  ({time.time() - t0:.0f}s)", flush=True)
        if best is None or met["mean_med"] < best[1]["mean_med"]:
            best = (m, met)
    joblib.dump(best[0], C.MODEL_DIR / f"{case}.joblib")
    pd.DataFrame(comp).to_csv(C.RESULT_DIR / f"model_comparison_{case}.csv", index=False)
    evaluate(case)


def evaluate(case):
    """Test-set metrics and plot of the saved model of a case."""
    _, _, te, te_b = split_both(case)
    m = joblib.load(C.MODEL_DIR / f"{case}.joblib")
    met, P = metrics(m, te[F.TARGETS], te)
    met_b, _ = metrics(m, te_b[F.TARGETS], te_b)
    parity_plot(case, te[F.TARGETS], P)
    pd.DataFrame([{"case": case, "model": m.kind, "test_set": "uniform", **met},
                  {"case": case, "model": m.kind, "test_set": "near-rail", **met_b}]).to_csv(
        C.RESULT_DIR / f"chosen_model_{case}.csv", index=False)


def summary():
    comp = pd.concat([pd.read_csv(C.RESULT_DIR / f"model_comparison_{c}.csv") for c in C.CASES])
    chosen = pd.concat([pd.read_csv(C.RESULT_DIR / f"chosen_model_{c}.csv") for c in C.CASES])
    comp.to_csv(C.RESULT_DIR / "model_comparison.csv", index=False)
    chosen.to_csv(C.RESULT_DIR / "chosen_models.csv", index=False)
    fmt = lambda v: f"{v:.4f}"
    print("Validation:")
    print(comp[["case", "model", "mean_med", "mean_p95"]].to_string(index=False, float_format=fmt))
    print("Test (chosen):")
    print(chosen[["case", "model", "test_set"] + [f"{t}_{s}" for t in F.TARGETS for s in ("med", "p95")]]
          .to_string(index=False, float_format=fmt))
    print("Test R2 (raw currents / training space):")
    print(chosen[["case", "test_set"] + [f"{t}_{s}" for t in F.TARGETS for s in ("r2_raw", "r2")]]
          .to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["summary"]:
        summary()
        sys.exit()
    if args[:1] == ["evaluate"]:          # re-score saved models without retraining
        for case in [a for a in args if a in C.CASES] or C.CASES:
            evaluate(case)
        summary()
        sys.exit()
    cases = [a for a in args if a in C.CASES] or C.CASES
    kinds = [a for a in args if a in KINDS] or KINDS
    for case in cases:
        train_case(case, kinds)
    if set(cases) == set(C.CASES):
        summary()
