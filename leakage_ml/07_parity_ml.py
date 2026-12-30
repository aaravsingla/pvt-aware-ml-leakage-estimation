"""Part C, steps 7-8: hierarchical ML leakage of the 8-bit parity checker vs SPICE.

For each corner and input vector: propagate logic through the 32 NAND2 instances,
look up each instance's Part B gate model (NAND2, its input combo, same corner) and
sum the gate leakages. The gate model is the spec one (results/gate_ml.csv); the same
sum is also built from the standalone gate model (results/gate_standalone.csv, when
present) and from the SPICE gate leakages of Part B, which isolates the error of
composing gates (inputs assumed at exactly 0/VDD, no loading) from the ML error.

Writes results/parity_ml.csv, results/parity_results.csv, figures/parity_parity.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import parity as P

COMBOS = ["00", "01", "10", "11"]


def combo_counts(vectors):
    """(n_vectors, 4) number of NAND2 instances seeing each input combo."""
    counts = np.zeros((len(vectors), len(COMBOS)), dtype=int)
    for i, vec in enumerate(vectors):
        _, combos = P.logic(vec)
        for c in combos.values():
            counts[i, COMBOS.index(c)] += 1
    return counts


def metrics_row(name, s, m):
    rel = (m - s) / s
    return {"prediction": name, "n": len(s), "spice_median_A": np.median(s),
            "pred_median_A": np.median(m), "bias": np.median(rel),
            "median_err": np.median(np.abs(rel)), "p95_err": np.percentile(np.abs(rel), 95),
            "mean_err": np.mean(np.abs(rel)), "max_err": np.max(np.abs(rel))}


def main():
    sp = pd.read_csv(C.RESULT_DIR / "parity_spice.csv", dtype={"vector": str})
    vectors = P.vectors()
    counts = combo_counts(vectors)
    vec_idx = {v: i for i, v in enumerate(vectors)}
    cnt = counts[sp["vector"].map(vec_idx).to_numpy()]
    corner = sp["corner"].to_numpy()

    def circuit_sum(path, col):
        gate = pd.read_csv(path, dtype={"combo": str})
        nand = gate[gate["gate"] == "NAND2"]
        # (corner, combo) -> leakage, as (n_corners, 4) arrays
        tab = nand.pivot(index="corner", columns="combo", values=col)[COMBOS]
        return (cnt * tab.loc[corner].to_numpy()).sum(axis=1)

    sp["leak_ml"] = circuit_sum(C.RESULT_DIR / "gate_ml.csv", "leak_ml")
    sp["leak_gate_spice_sum"] = circuit_sum(C.RESULT_DIR / "gate_ml.csv", "leak_spice")
    rows = [("ML (hierarchical: transistor ML -> NAND2 at SPICE nodes -> circuit)", "leak_ml")]
    if (C.RESULT_DIR / "gate_standalone.csv").exists():
        sp["leak_ml_standalone"] = circuit_sum(C.RESULT_DIR / "gate_standalone.csv", "leak_ml")
        rows.append(("ML, standalone NAND2 (no SPICE input)", "leak_ml_standalone"))
    rows.append(("Sum of SPICE NAND2 leakages (composition only)", "leak_gate_spice_sum"))
    sp.to_csv(C.RESULT_DIR / "parity_ml.csv", index=False)

    s = sp["leak_spice"].to_numpy()
    tab = pd.DataFrame([metrics_row(name, s, sp[col].to_numpy()) for name, col in rows])
    tab.to_csv(C.RESULT_DIR / "parity_results.csv", index=False)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4e}"))

    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.scatter(s, sp["leak_ml"], s=3, alpha=0.25, color="#2a6fdb", rasterized=True,
               label=f"ML ({len(s):,} = 512 vectors x {sp['corner'].nunique()} corners)")
    lo, hi = min(s.min(), sp["leak_ml"].min()) * 0.8, max(s.max(), sp["leak_ml"].max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color="#333", lw=1)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
           xlabel="SPICE leakage, full netlist (A)", ylabel="ML leakage, sum of gates (A)",
           title="8-bit parity checker: hierarchical ML vs SPICE")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, markerscale=3)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "parity_parity.png", dpi=150)


if __name__ == "__main__":
    main()
