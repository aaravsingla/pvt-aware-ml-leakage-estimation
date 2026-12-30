"""Part B, steps 4-5: predict gate leakage from the four transistor models and compare
with the SPICE reference.

For every (gate, combo, corner) row of results/gate_spice.csv:
  1. node voltages: inputs at their ideal 0/VDD level; the internal nodes (series-stack
     node x in NAND2 / y in NOR2, output, n1) either
       spec       : pre-recorded from the SPICE run (course slides' intermediate-node approach), or
       standalone : from the ML models alone, each solved by bisection on KCL, i.e. the
                    voltage at which the ML currents of the devices on the node balance
                    (source currents taken as -(Id + Ig + Ib)). Output and n1 end up ~1e-7 V
                    off their rail; leaving them exactly on it puts every ON device at
                    Vds = 0 exactly, a point absent from the training data (ekv_z jumps
                    there), which cost ~0.2% mean gate error,
  2. each transistor's (Vd, Vg, Vs, Vb) -> pick its case model (ON/OFF from the gate bias),
  3. predict (Id, Ig, Is, Ib) with the case model,
  4. combine into the gate leakage two ways:
       direct   : -sum of currents of terminals on VDD and on inputs held at '1'
       tellegen : sum over devices of (V_t - V_s)(-I_t) / VDD  (power / VDD)
     Both equal the SPICE definition when KCL holds; the Tellegen form multiplies the
     ill-conditioned channel current of ON devices (Vds ~ 0) by ~0, so it is the
     reported ML prediction. ON devices with |Vds| < 1 mV skip the channel term
     entirely (checked with --oracle: no measurable change against SPICE).
  5. leakage components in the textbook per-pattern form, summed over devices:
       Isub  = channel current of OFF devices, min(|Id|, |Is|)
       Igate = |Ig|,   Ibody = |Ib|
     (a breakdown only: their sum double-counts currents that pass through two devices).

Modes
  (default)       spec: ML currents at the SPICE node voltages -> deliverables 6 and 7
  --standalone    standalone ML prediction (no SPICE input at all), an extension
  --oracle        single-transistor SPICE runs at the SPICE node voltages instead of the
                  ML models: isolates the error of the composition itself, and gives the
                  SPICE reference for the components

Writes results/gate_ml.csv, results/gate_results.csv, figures/gate_parity.png (spec mode),
the same with a _standalone / _oracle suffix for the other modes (gate_standalone.csv,
gate_oracle.csv), and results/gate_components.csv (when spec and oracle both exist)."""
import functools
import sys
from concurrent.futures import ThreadPoolExecutor

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
import gates as G

VDS_ON_DROP = 1e-3   # V
NODES = ("out", "x", "y", "n1")
STACK = ("x", "y")
RAIL = ("out", "n1")
RAIL_WINDOW = (-0.02, 0.01)   # V around the logic level searched for out / n1 (asymmetric,
                              # so no bisection step lands exactly on the rail)
BISECT_ITERS = 60    # VDD / 2^60 ~ 1e-18 V
SWEEPS = 2           # alternate stack-node and rail-node solves
COMPONENTS = ("sub", "gate", "body")

DEV_CASE = {("n", True): "nmos_on", ("n", False): "nmos_off",
            ("p", True): "pmos_on", ("p", False): "pmos_off"}


def spice_volts(spice_df):
    return spice_df[[f"v_{n}" for n in NODES]].set_axis(NODES, axis=1)


def ideal_volts(spice_df):
    """Output and n1 at their logic rail; stack nodes at VDD/2 (placeholder, solved later)."""
    volts = pd.DataFrame(np.nan, index=spice_df.index, columns=NODES)
    for idx, r in spice_df.iterrows():
        for n, lv in G.logic_levels(r["gate"], r["combo"]).items():
            volts.at[idx, n] = lv * r["vdd"]
        for n in G.GATES[r["gate"]]["internal"]:
            if n in STACK:
                volts.at[idx, n] = r["vdd"] / 2
    return volts


def instances(spice_df, volts):
    """One row per transistor instance with its terminal voltages and corner."""
    recs = []
    for idx, r in spice_df.iterrows():
        g = G.GATES[r["gate"]]
        vdd = r["vdd"]
        v = {"vdd": vdd, "0": 0.0}
        v.update({inp: vdd * int(bit) for inp, bit in zip(g["inputs"], r["combo"])})
        v.update({n: volts.at[idx, n] for n in NODES if not np.isnan(volts.at[idx, n])})
        for name, typ, d, gn, s, b, w in g["fets"]:
            w = r.get(f"w_{name}", w)          # per-instance width (random-W study)
            vg = v[gn]
            on = vg > vdd / 2 if typ == "n" else vg < vdd / 2
            case = DEV_CASE[(typ, on)]
            vg_case, vb_case = {"nmos_on": (vdd, 0.0), "nmos_off": (0.0, 0.0),
                                "pmos_on": (0.0, vdd), "pmos_off": (vdd, vdd)}[case]
            rec = {"row": idx, "fet": name, "case": case, "vdd": vdd, "temp": r["temp"], "w": w,
                   "vd": v[d], "vs": v[s], "vg": vg_case, "vb": vb_case,
                   "vg_node": vg, "nd": d, "ng": gn, "ns": s, "nb": b}
            rec.update({k: r[f"{typ}_{k}"] for k in C.PROC_PARAMS})
            recs.append(rec)
    return pd.DataFrame(recs)


@functools.cache
def case_model(case):
    return joblib.load(C.MODEL_DIR / f"{case}.joblib")


def predict_ml(inst):
    out = pd.DataFrame(index=inst.index, columns=["id", "ig", "is", "ib"], dtype=float)
    for case, grp in inst.groupby("case"):
        out.loc[grp.index] = case_model(case).predict_df(grp).to_numpy()
    return out


def predict_oracle(inst):
    gen = __import__("01_generate_transistor_data")

    def one(rec):
        return gen.simulate(rec["case"], rec)

    with ThreadPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(one, inst.to_dict("records")))
    return pd.DataFrame(res, index=inst.index, columns=["id", "ig", "is", "ib"])


def solve_nodes(spice_df, volts, nodes):
    """Bisection on KCL at each of the given nodes of every row: the summed ML current
    flowing out of the node's transistors into the node falls monotonically as the node
    voltage rises. Stack nodes are searched over [0, VDD], output / n1 over RAIL_WINDOW
    around their current value; the other nodes are held fixed."""
    inst = instances(spice_df, volts)
    keys = pd.MultiIndex.from_tuples(
        [(r, n) for n in nodes for r in volts.index[volts[n].notna()]], names=["row", "node"])
    if not len(keys):
        return volts
    v0 = pd.Series([volts.at[r, n] for r, n in keys], index=keys)
    if nodes == STACK:
        lo = pd.Series(0.0, index=keys)
        hi = pd.Series(spice_df.loc[keys.get_level_values("row"), "vdd"].to_numpy(), index=keys)
    else:
        lo, hi = v0 + RAIL_WINDOW[0], v0 + RAIL_WINDOW[1]
    term = {t: inst[f"n{t}"].isin(nodes) for t in "dsg"}
    sub = inst[term["d"] | term["s"] | term["g"]].copy()
    key = {t: pd.MultiIndex.from_arrays([sub["row"], sub[f"n{t}"]])[term[t][sub.index].to_numpy()]
           for t in "dsg"}
    for _ in range(BISECT_ITERS):
        mid = (lo + hi) / 2
        sub.loc[term["d"][sub.index], "vd"] = mid.loc[key["d"]].to_numpy()
        sub.loc[term["s"][sub.index], "vs"] = mid.loc[key["s"]].to_numpy()
        cur = predict_ml(sub)
        # source current from KCL of the other terminals, -(Id + Ig + Ib): the Is model is
        # the least accurate one, and at a weakly-ON stacked device Is is a small
        # difference of channel and junction currents (random-W NOR2 max error 55% -> 11%).
        # Gate terminals on the node (n1 driving the output inverter) add their Ig.
        i_s = -(cur["id"] + cur["ig"] + cur["ib"])
        into_node = pd.concat([
            pd.Series(cur["id"][term["d"][sub.index]].to_numpy(), index=key["d"]),
            pd.Series(i_s[term["s"][sub.index]].to_numpy(), index=key["s"]),
            pd.Series(cur["ig"][term["g"][sub.index]].to_numpy(), index=key["g"])])
        low = into_node.groupby(level=[0, 1]).sum().reindex(keys, fill_value=0.0) > 0
        lo[low] = mid[low]
        hi[~low] = mid[~low]
    volts = volts.copy()
    for (r, n), v in ((lo + hi) / 2).items():
        volts.at[r, n] = v
    return volts


def ml_volts(spice_df):
    """Standalone node voltages: start from the logic levels, then alternate KCL solves of
    the stack nodes and of the output / n1 nodes (they couple only weakly)."""
    volts = ideal_volts(spice_df)
    for _ in range(SWEEPS):
        volts = solve_nodes(spice_df, volts, STACK)
        volts = solve_nodes(spice_df, volts, RAIL)
    return volts


def combine(spice_df, inst, cur):
    """Gate leakage from per-terminal currents: direct rail sum, Tellegen form, components."""
    inst = inst.join(cur)
    out = {}
    for row, grp in inst.groupby("row"):
        r = spice_df.loc[row]
        terms = {(f, t): grp.loc[grp["fet"] == f, f"i{t}"].iloc[0]
                 for f in grp["fet"] for t in "dgsb"}
        p = 0.0
        comp = dict.fromkeys(COMPONENTS, 0.0)
        for _, d in grp.iterrows():
            vb = d["vdd"] if d["nb"] == "vdd" else 0.0
            # power absorbed by the device, referenced to its source node. The channel
            # term of an ON device at |Vds| < VDS_ON_DROP is skipped: it is bounded by
            # |Vds|/VDD of the device current (negligible), while its ML current is
            # ill-conditioned there.
            vds = d["vd"] - d["vs"]
            if not (d["case"].endswith("_on") and abs(vds) < VDS_ON_DROP):
                p -= vds * d["id"]
            p -= (d["vg_node"] - d["vs"]) * d["ig"] + (vb - d["vs"]) * d["ib"]
            if d["case"].endswith("_off"):
                comp["sub"] += min(abs(d["id"]), abs(d["is"]))
            comp["gate"] += abs(d["ig"])
            comp["body"] += abs(d["ib"])
        out[row] = {"leak_ml_direct": G.leakage_from_terminals(terms, r["gate"], r["combo"])[0],
                    "leak_ml_tellegen": p / r["vdd"],
                    **{f"i{k}_ml": v for k, v in comp.items()}}
    return pd.DataFrame.from_dict(out, orient="index")


def gate_table(df, pred="leak_ml"):
    rows = []
    for (gate, combo), g in df.groupby(["gate", "combo"], sort=False):
        s, m = g["leak_spice"].to_numpy(), g[pred].to_numpy()
        rel = (m - s) / s
        rows.append({"gate": gate, "combo": combo, "n": len(g),
                     "spice_median_A": np.median(s), "ml_median_A": np.median(m),
                     "bias": np.median(rel), "median_err": np.median(np.abs(rel)),
                     "p95_err": np.percentile(np.abs(rel), 95), "mean_err": np.mean(np.abs(rel)),
                     **{f"i{k}_median_A": np.median(g[f"i{k}_ml"]) for k in COMPONENTS}})
    return pd.DataFrame(rows)


def component_table():
    """ML vs SPICE (oracle) leakage components per gate and input combo."""
    ml = pd.read_csv(C.RESULT_DIR / "gate_ml.csv", dtype={"combo": str})
    orc = pd.read_csv(C.RESULT_DIR / "gate_oracle.csv", dtype={"combo": str})
    rows = []
    for (gate, combo), g in ml.groupby(["gate", "combo"], sort=False):
        o = orc.loc[g.index]
        total = sum(o[f"i{k}_ml"] for k in COMPONENTS)
        row = {"gate": gate, "combo": combo}
        for k in COMPONENTS:
            s, m = o[f"i{k}_ml"].to_numpy(), g[f"i{k}_ml"].to_numpy()
            row[f"i{k}_spice_median_A"] = np.median(s)
            row[f"i{k}_ml_median_A"] = np.median(m)
            row[f"i{k}_median_err"] = np.median(np.abs(m / s - 1))
            row[f"i{k}_share"] = np.median(o[f"i{k}_ml"] / total)
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(C.RESULT_DIR / "gate_components.csv", index=False)
    return tab


def parity_plot(df, path, title):
    fig, ax = plt.subplots(figsize=(6.2, 6))
    colors = {"INV": "#2a6fdb", "NAND2": "#d9480f", "NOR2": "#2b8a3e", "AND2": "#862e9c", "OR2": "#0c8599"}
    for gate, g in df.groupby("gate", sort=False):
        ax.scatter(g["leak_spice"], g["leak_ml"], s=6, alpha=0.5, color=colors[gate], label=gate,
                   rasterized=True)
    lo = min(df["leak_spice"].min(), df["leak_ml"].min()) * 0.8
    hi = max(df["leak_spice"].max(), df["leak_ml"].max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color="#333", lw=1)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
           xlabel="SPICE leakage (A)", ylabel="ML leakage (A)", title=title)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(mode="ml"):
    spice_df = pd.read_csv(C.RESULT_DIR / "gate_spice.csv", dtype={"combo": str})
    if mode == "standalone":
        volts = ml_volts(spice_df)
    else:
        volts = spice_volts(spice_df)
    inst = instances(spice_df, volts)
    cur = predict_oracle(inst) if mode == "oracle" else predict_ml(inst)
    df = spice_df.join(volts.add_prefix("vpred_")).join(combine(spice_df, inst, cur))
    df["leak_ml"] = df["leak_ml_tellegen"]
    sfx = "" if mode == "spec" else f"_{mode}"
    df.to_csv(C.RESULT_DIR / f"gate_{'ml' if mode == 'spec' else mode}.csv", index=False)
    tab = gate_table(df)
    tab.to_csv(C.RESULT_DIR / f"gate_results{sfx}.csv", index=False)
    gate_table(df, "leak_ml_direct").to_csv(C.RESULT_DIR / f"gate_results_direct{sfx}.csv", index=False)
    label = {"spec": "ML at SPICE node voltages", "standalone": "ML (standalone)",
             "oracle": "SPICE-oracle"}[mode]
    parity_plot(df, C.FIG_DIR / f"gate_parity{sfx}.png",
                f"Gate leakage, {label} vs SPICE\n18 cases x 200 corners")
    fmt = lambda v: f"{v:.3e}" if abs(v) < 1e-6 else f"{v:.4f}"
    print(tab.drop(columns=[f"i{k}_median_A" for k in COMPONENTS]).to_string(index=False, float_format=fmt))
    rel = np.abs(df["leak_ml"] / df["leak_spice"] - 1)
    reld = np.abs(df["leak_ml_direct"] / df["leak_spice"] - 1)
    print(f"\nAll gates (Tellegen): median err {rel.median():.4%}, mean {rel.mean():.4%}, "
          f"p95 {rel.quantile(.95):.4%}, max {rel.max():.4%}, under 1%: {(rel < 0.01).mean():.1%}")
    print(f"All gates (direct)  : median err {reld.median():.4%}, mean {reld.mean():.4%}, "
          f"p95 {reld.quantile(.95):.4%}")
    if mode == "standalone":
        dv = (volts[list(STACK)] - spice_volts(spice_df)[list(STACK)]).abs().stack()
        print(f"Stack-node voltage vs SPICE: median |dV| {dv.median() * 1e3:.3f} mV, "
              f"p95 {dv.quantile(.95) * 1e3:.2f} mV, max {dv.max() * 1e3:.2f} mV")
    if (C.RESULT_DIR / "gate_ml.csv").exists() and (C.RESULT_DIR / "gate_oracle.csv").exists():
        print(component_table().to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main("oracle" if "--oracle" in sys.argv else "standalone" if "--standalone" in sys.argv else "spec")
