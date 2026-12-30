"""Error analysis for the report: where are the largest gate / circuit errors?

Writes figures/error_vs_corner.png (gate and parity |error| against temperature, VDD,
NMOS/PMOS vth0) and results/error_analysis.csv (median/p95 error per condition bin),
and prints the worst gate cases and corners."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

FACTORS = [("temp", "Temperature (°C)"), ("vdd", "VDD (V)"),
           ("n_vth0", "NMOS vth0 (V)"), ("p_vth0", "PMOS vth0 (V)")]


def binned(x, e, bins=8):
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    return [(0.5 * (edges[i] + edges[i + 1]), np.median(e[idx == i]), np.percentile(e[idx == i], 95))
            for i in range(bins)]


def main():
    corners = pd.read_csv(C.RESULT_DIR / "corners.csv", index_col="corner")
    gate = pd.read_csv(C.RESULT_DIR / "gate_ml.csv", dtype={"combo": str})
    gate["err"] = np.abs(gate["leak_ml"] / gate["leak_spice"] - 1)
    par = pd.read_csv(C.RESULT_DIR / "parity_ml.csv", dtype={"vector": str})
    par = par.join(corners, on="corner")
    par["err"] = np.abs(par["leak_ml"] / par["leak_spice"] - 1)

    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (f, label) in zip(axes, FACTORS):
        for name, df, color in (("gates", gate, "#2a6fdb"), ("parity", par, "#d9480f")):
            b = binned(df[f].to_numpy(), df["err"].to_numpy() * 100)
            ax.plot([x for x, _, _ in b], [m for _, m, _ in b], marker="o", color=color,
                    label=f"{name} median")
            ax.plot([x for x, _, _ in b], [p for _, _, p in b], marker="o", ls="--",
                    color=color, alpha=0.6, label=f"{name} p95")
            rows += [{"set": name, "factor": f, "bin_center": x, "median_err": m / 100,
                      "p95_err": p / 100} for x, m, p in b]
        ax.set(xlabel=label, ylabel="|ML/SPICE − 1| (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Leakage prediction error vs corner conditions (8 equal-count bins)", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "error_vs_corner.png", dpi=150)
    pd.DataFrame(rows).to_csv(C.RESULT_DIR / "error_analysis.csv", index=False)

    print("Worst 10 gate rows:")
    print(gate.sort_values("err", ascending=False)[
        ["gate", "combo", "corner", "temp", "vdd", "n_vth0", "p_vth0", "err"]].head(10)
        .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nCorners with the largest median gate error:")
    print(gate.groupby("corner")["err"].median().sort_values(ascending=False).head(5)
          .to_frame().join(corners[["temp", "vdd", "n_vth0", "p_vth0"]]).to_string())
    print("\nError per gate type (median, mean, p95):")
    print(gate.groupby("gate", sort=False)["err"].agg(["median", "mean", lambda e: e.quantile(.95)])
          .to_string(float_format=lambda v: f"{v:.4f}"))
    sets = {"gates": gate, "parity": par}
    path = C.RESULT_DIR / "gate_standalone.csv"
    if path.exists():
        alone = pd.read_csv(path, dtype={"combo": str})
        alone["err"] = np.abs(alone["leak_ml"] / alone["leak_spice"] - 1)
        sets["gates standalone"] = alone
        print("\nWorst 6 standalone gate rows:")
        print(alone.sort_values("err", ascending=False)[
            ["gate", "combo", "corner", "temp", "vdd", "n_vth0", "p_vth0", "err"]].head(6)
            .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nSpearman correlation of |error| with corner parameters ({', '.join(sets)}):")
    for f, _ in FACTORS:
        print(f"  {f:7s} " + "  ".join(f"{d[[f, 'err']].corr('spearman').iloc[0, 1]:+.2f}"
                                        for d in sets.values()))


if __name__ == "__main__":
    main()
