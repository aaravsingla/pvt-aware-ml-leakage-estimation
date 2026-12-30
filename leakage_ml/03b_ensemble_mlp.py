"""Part A, optional refinement: an MLP seed ensemble as a fifth candidate per case.

Take the case's MLP (the saved model if the MLP was chosen, otherwise refitted with the
same settings), train N_SEEDS-1 more MLPs per terminal (same features, same
validation-selected target transform, different random seeds) and average them. The
ensemble replaces the chosen model only if its validation score is better.
Re-writes saved_models/<case>.joblib, results/chosen_model_<case>.csv and the plots."""
import sys

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd

import config as C
import features as F
from ml_models import CaseModel, SeedEnsemble, make_model

train = __import__("03_train_models")
N_SEEDS = 5
N_JOBS = 1      # parallel fits; set by --jobs N


def refine(case):
    tr, va, _, _ = train.split_both(case)
    Xtr, Xva = F.make_features(tr), F.make_features(va)
    chosen = joblib.load(C.MODEL_DIR / f"{case}.joblib")
    before, _ = train.metrics(chosen, va[F.TARGETS], va)
    if chosen.kind == "MLP":
        model = chosen
    else:
        print(f"{case}: chosen model is {chosen.kind}, refitting the MLP", flush=True)
        model = CaseModel("MLP").fit(tr, va, n_jobs=N_JOBS)
    for t in F.TARGETS:
        tf = model.tf[t]
        members = Parallel(n_jobs=N_JOBS)(
            delayed(make_model("MLP", seed=C.SEED_MODELS + k).fit)(
                Xtr, tf.fwd(tr[t].to_numpy(), tr), Xva, tf.fwd(va[t].to_numpy(), va))
            for k in range(1, N_SEEDS))
        model.models[t] = SeedEnsemble([model.models[t]] + members)
        print(f"{case} {t}: {N_SEEDS} seeds done", flush=True)
    after, _ = train.metrics(model, va[F.TARGETS], va)
    print(f"{case}: val mean-median {chosen.kind} {before['mean_med']:.4f} -> ensemble "
          f"{after['mean_med']:.4f}", flush=True)
    if after["mean_med"] >= before["mean_med"]:
        print(f"{case}: ensemble not better, kept {chosen.kind}")
        return
    model.kind = f"MLP ({N_SEEDS}-seed ensemble)"
    joblib.dump(model, C.MODEL_DIR / f"{case}.joblib")
    train.evaluate(case)
    comp = pd.read_csv(C.RESULT_DIR / f"model_comparison_{case}.csv")
    comp = comp[comp["model"] != model.kind]
    comp = pd.concat([comp, pd.DataFrame([{"case": case, "model": model.kind, **after}])])
    comp.to_csv(C.RESULT_DIR / f"model_comparison_{case}.csv", index=False)


if __name__ == "__main__":
    if "--jobs" in sys.argv:
        N_JOBS = int(sys.argv[sys.argv.index("--jobs") + 1])
    for case in [a for a in sys.argv[1:] if a in C.CASES] or C.CASES:
        refine(case)
