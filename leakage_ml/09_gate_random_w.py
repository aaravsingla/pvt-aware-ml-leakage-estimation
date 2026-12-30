"""Extra check: gate models at random per-transistor widths (the TA asked for sizes to be
explored over various W; Parts B/C use one fixed sizing).

24 fresh PVT corners (seed SEED_CORNERS + 1); at each corner and for each gate, every
transistor gets its own random W in W_RANGE (shared by the gate's input combos), giving
24 x 18 = 432 gate cases. SPICE reference as in 04_gate_spice.py, ML prediction as in
05_gate_ml.py, both the spec way (SPICE node voltages) and standalone.

Writes results/gate_random_w.csv, results/gate_random_w_results.csv (spec),
results/gate_random_w_results_standalone.csv, figures/gate_parity_random_w.png."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config as C
import gates as G
import sampling

gs = __import__("04_gate_spice")
gm = __import__("05_gate_ml")
N_CORNERS = 24


def main():
    corners = pd.DataFrame(sampling.corners(N_CORNERS, seed=C.SEED_CORNERS + 1))
    rng = np.random.default_rng(C.SEED_CORNERS + 2)
    widths = {(gate, ci): {f[0]: rng.uniform(*C.W_RANGE) for f in G.GATES[gate]["fets"]}
              for ci in range(N_CORNERS) for gate in G.GATES}
    jobs = [(g, c, ci) for g in G.GATES for c in G.input_combos(g) for ci in range(N_CORNERS)]

    def one(job):
        w = widths[(job[0], job[2])]
        return {**gs.simulate(job, corners, w), **{f"w_{k}": v for k, v in w.items()}}

    with ThreadPoolExecutor(max_workers=10) as ex:
        spice_df = pd.DataFrame(list(ex.map(one, jobs)))
    print("failed SPICE rows:", int(spice_df["leak_spice"].isna().sum()))
    def predict(volts):
        inst = gm.instances(spice_df, volts)
        return gm.combine(spice_df, inst, gm.predict_ml(inst))["leak_ml_tellegen"]

    df = spice_df.copy()
    df["leak_ml"] = predict(gm.spice_volts(spice_df))              # spec: SPICE node voltages
    volts = gm.ml_volts(spice_df)                                   # standalone extension
    df = df.join(volts.add_prefix("vpred_"))
    df["leak_ml_standalone"] = predict(volts)
    df.to_csv(C.RESULT_DIR / "gate_random_w.csv", index=False)
    for sfx, col in (("", "leak_ml"), ("_standalone", "leak_ml_standalone")):
        sub = df.assign(leak_ml=df[col], **{f"i{k}_ml": np.nan for k in gm.COMPONENTS})
        tab = gm.gate_table(sub).drop(columns=[f"i{k}_median_A" for k in gm.COMPONENTS])
        tab.to_csv(C.RESULT_DIR / f"gate_random_w_results{sfx}.csv", index=False)
        rel = np.abs(df[col] / df["leak_spice"] - 1)
        print(f"\n[{col}]")
        print(tab[["gate", "combo", "bias", "median_err", "p95_err", "mean_err"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"All: median {rel.median():.4%}, mean {rel.mean():.4%}, "
              f"p95 {rel.quantile(.95):.4%}, max {rel.max():.4%}")
    gm.parity_plot(df, C.FIG_DIR / "gate_parity_random_w.png",
                   f"Gate leakage at random W, ML at SPICE nodes vs SPICE\n{len(df)} cases")
    rel = np.abs(df["leak_ml_standalone"] / df["leak_spice"] - 1)
    wcols = [c for c in df.columns if c.startswith("w_")]
    print("\nWorst standalone rows:")
    print(df.assign(err=rel).sort_values("err", ascending=False)
          [["gate", "combo", "corner", "temp", "vdd", "err"] + wcols].head(6)
          .to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
