"""Part A data check: Kirchhoff residual per case and the three trend plots
(OFF current vs temperature, OFF current vs vth0, gate current vs toxe)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

COLORS = {"nmos": "#2a6fdb", "pmos": "#d9480f"}


def load(case):
    return pd.read_csv(C.DATA_DIR / f"{case}.csv")


def kirchhoff_table():
    rows = []
    for case in C.CASES:
        df = load(case)
        cur = df[["id", "ig", "is", "ib"]].to_numpy()
        resid = cur.sum(axis=1)
        scale = np.abs(cur).max(axis=1)
        rel = np.abs(resid) / scale
        rows.append({
            "case": case,
            "n": len(df),
            "max_abs_residual_A": np.abs(resid).max(),
            "median_abs_residual_A": np.median(np.abs(resid)),
            "median_rel_residual": np.median(rel),
            "p95_rel_residual": np.percentile(rel, 95),
            "max_rel_residual": rel.max(),
        })
    return pd.DataFrame(rows)


def binned(ax, x, y, color, label, bins=12):
    edges = np.linspace(x.min(), x.max(), bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, bins - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = [np.median(y[idx == i]) for i in range(bins)]
    ax.scatter(x, y, s=3, alpha=0.15, color=color, rasterized=True)
    ax.plot(centers, med, color=color, lw=2.2, marker="o", ms=4, label=f"{label} (bin median)")


def off_subset(df):
    # strong drain-source bias so subthreshold conduction dominates |Id|
    return df[np.abs(df["vd"] - df["vs"]) > 0.5 * df["vdd"]]


def trend_plots():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for dev in ("nmos", "pmos"):
        off = off_subset(load(f"{dev}_off"))
        binned(axes[0], off["temp"].to_numpy(), np.abs(off["id"]).to_numpy(), COLORS[dev], f"{dev.upper()} OFF")
        x = np.abs(off["vth0"].to_numpy())
        binned(axes[1], x, np.abs(off["id"]).to_numpy(), COLORS[dev], f"{dev.upper()} OFF")
        on = load(f"{dev}_on")
        binned(axes[2], on["toxe"].to_numpy() * 1e9, np.abs(on["ig"]).to_numpy(), COLORS[dev], f"{dev.upper()} ON")
    axes[0].set(xlabel="Temperature (°C)", ylabel="|I_D| OFF (A)", title="OFF current vs temperature")
    axes[1].set(xlabel="|vth0| (V)", ylabel="|I_D| OFF (A)", title="OFF current vs vth0")
    axes[2].set(xlabel="toxe (nm)", ylabel="|I_G| ON (A)", title="Gate current vs toxe")
    for ax in axes:
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle(f"{C.TECH}, VDD = {C.VDD_NOM} V ±10 %  (OFF plots use |Vd−Vs| > VDD/2)", fontsize=10)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "data_check_trends.png", dpi=150)


def main():
    kt = kirchhoff_table()
    kt.to_csv(C.RESULT_DIR / "kirchhoff_check.csv", index=False)
    print(kt.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
    trend_plots()
    for case in C.CASES:
        df = load(case)
        print(case, "current ranges |I| (A):",
              {t: f"{np.abs(df[t]).min():.1e}..{np.abs(df[t]).max():.1e}" for t in ("id", "ig", "is", "ib")})


if __name__ == "__main__":
    main()
