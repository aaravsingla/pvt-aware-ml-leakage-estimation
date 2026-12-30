"""Optional refinement: retrain selected terminals of the OFF-state models with extra data.

Why: OFF-state Is and Ig are the only transistor currents above the 1% median-error target
(3.4-4.4%). A learning-curve test showed more data helps Is; Ig is less certain, so both are tried.
Only the chosen terminals are refitted, with the same target transform and the same validation and
test rows as the shipped models, so before and after are directly comparable. Other terminals are
untouched.

Safe by construction: nothing in saved_models/, data/<case>.csv or results/ is modified.
  data/<case>_extra.csv               extra training rows (new seeds, never validation or test)
  saved_models_retrain/<case>.joblib  candidate bundle (a terminal is replaced only if its validation
                                      score improved; otherwise the shipped terminal is kept)
  results/retrain_<case>.csv          before / after metrics per terminal and set

Usage (from leakage_ml/):
  python 12_retrain_off_state.py generate [N_UNIFORM [N_BOUNDARY]]       # default 15000 5000 per case
  python 12_retrain_off_state.py train <nmos_off|pmos_off> [terminals] [--seeds 5] [--jobs 1] [--quick]
        terminals: comma list, default is,ig        --quick: tiny run to test the code path only
To adopt a candidate: copy saved_models_retrain/<case>.joblib over saved_models/<case>.joblib, then
re-run 03_train_models.py evaluate, 05_gate_ml.py, 05_gate_ml.py --standalone, 07_parity_ml.py.
"""
import copy
import sys
from concurrent.futures import ThreadPoolExecutor

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import config as C
import features as F
from ml_models import SeedEnsemble, make_model

gen = __import__("01_generate_transistor_data")
train = __import__("03_train_models")
OFF_CASES = ["nmos_off", "pmos_off"]
OUT_MODELS = C.ROOT / "saved_models_retrain"
OUT_MODELS.mkdir(exist_ok=True)


def generate(n_uniform, n_boundary):
    for case in OFF_CASES:
        i = C.CASES.index(case)
        parts = [gen.draw_case(case, n_uniform, C.SEED_DATA + 1000 + i),
                 gen.draw_case_boundary(case, n_boundary, C.SEED_DATA + 2000 + i)]
        df = pd.concat(parts, ignore_index=True)
        rows = df.to_dict("records")
        with ThreadPoolExecutor(max_workers=10) as ex:
            res = list(ex.map(lambda r: gen.simulate(case, r), rows))
        df[["id", "ig", "is", "ib"]] = np.array(res)
        bad = int(df[["id", "ig", "is", "ib"]].isna().any(axis=1).sum())
        df = df.dropna(subset=["id", "ig", "is", "ib"])
        df[gen.COLS].to_csv(C.DATA_DIR / f"{case}_extra.csv", index=False)
        print(f"{case}: {len(df)} extra rows written ({bad} failed and dropped)", flush=True)


def predict(model, t, df):
    return model.tf[t].inv(model.models[t].predict(F.make_features(df)), df)


def stats(model, t, df):
    y, p = df[t].to_numpy(), predict(model, t, df)
    e = F.rel_err(p, y)
    return {"median": np.median(e), "p95": np.percentile(e, 95), "mean": e.mean(),
            "r2_raw": r2_score(y, p), "score": np.sqrt(np.median(e) * np.percentile(e, 95))}


def retrain(case, terminals, n_seeds, n_jobs, quick):
    tr, va, te, te_b = train.split_both(case)
    extra = pd.read_csv(C.DATA_DIR / f"{case}_extra.csv")
    tr_all = pd.concat([tr, extra], ignore_index=True)
    print(f"{case}: train {len(tr)} + extra {len(extra)} = {len(tr_all)}, val {len(va)}, "
          f"test {len(te)} / {len(te_b)}", flush=True)
    old = joblib.load(C.MODEL_DIR / f"{case}.joblib")
    new = copy.deepcopy(old)
    Xtr, Xva = F.make_features(tr_all), F.make_features(va)
    rows = []
    for t in terminals:
        tf = old.tf[t]                                   # same transform as the shipped model
        ztr, zva = tf.fwd(tr_all[t].to_numpy(), tr_all), tf.fwd(va[t].to_numpy(), va)

        def fit_one(k):
            m = make_model("MLP", seed=C.SEED_MODELS + 100 + k)
            if quick:                                    # code-path test only
                m.est.steps[-1][1].max_iter = 20
            return m.fit(Xtr, ztr, Xva, zva)

        members = Parallel(n_jobs=n_jobs)(delayed(fit_one)(k) for k in range(n_seeds))
        cand = SeedEnsemble(members)
        before = {"val": stats(old, t, va), "test uniform": stats(old, t, te),
                  "test near-rail": stats(old, t, te_b)}
        saved = new.models[t]
        new.models[t] = cand
        after = {"val": stats(new, t, va), "test uniform": stats(new, t, te),
                 "test near-rail": stats(new, t, te_b)}
        better = after["val"]["score"] < before["val"]["score"]
        if not better:
            new.models[t] = saved                        # keep the shipped terminal
        print(f"{case} {t}: validation score {before['val']['score']:.4f} -> "
              f"{after['val']['score']:.4f}  => {'REPLACED' if better else 'kept shipped'}", flush=True)
        for s in before:
            for ver, d in (("shipped", before[s]), ("retrained", after[s])):
                rows.append({"case": case, "terminal": t, "set": s, "version": ver,
                             "n_train": len(tr) if ver == "shipped" else len(tr_all),
                             "replaced": better, **d})
    if quick:
        print("--quick: tiny fits, results are meaningless; nothing is adopted")
    joblib.dump(new, OUT_MODELS / f"{case}.joblib")
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULT_DIR / f"retrain_{case}.csv", index=False)
    print(out.drop(columns=["score"]).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["generate"]:
        nums = [int(x) for x in a[1:3]]
        generate(*(nums + [15000, 5000][len(nums):]))
    elif a[:1] == ["train"] and len(a) >= 2 and a[1] in OFF_CASES:
        flag = lambda name, d: int(a[a.index(name) + 1]) if name in a else d
        terms = a[2].split(",") if len(a) > 2 and not a[2].startswith("--") else ["is", "ig"]
        assert set(terms) <= set(F.TARGETS), terms
        retrain(a[1], terms, flag("--seeds", 5), flag("--jobs", 1), "--quick" in a)
    else:
        sys.exit(__doc__)
