"""Part B, step 3: SPICE reference for INV, NAND2, NOR2, AND2, OR2 at every input
combination and the shared 200 PVT corners (evaluation only, never used for training).

Writes results/gate_spice.csv: one row per (gate, combo, corner) with the corner,
SPICE node voltages, source currents and the leakage
    leak_spice = I_delivered(VDD) + sum of I_delivered(inputs at '1').
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config as C
import gates as G
import sampling
import spice

CORNERS = pd.DataFrame(sampling.corners())


def corner_proc(cr):
    return ({k: cr[f"n_{k}"] for k in C.PROC_PARAMS},
            {k: cr[f"p_{k}"] for k in C.PROC_PARAMS})


def gate_netlist(gate, combo, cr, include, widths=None):
    g = G.GATES[gate]
    vdd = cr["vdd"]
    nproc, pproc = corner_proc(cr)
    src = [f"Vdd vdd 0 {vdd:.9f}"]
    src += [f"V{inp} {inp} 0 {vdd if bit == '1' else 0.0:.9f}"
            for inp, bit in zip(g["inputs"], combo)]
    probes = ["v(out)"] + [f"v({n})" for n in g["internal"]]
    probes += ["i(vdd)"] + [f"i(v{inp})" for inp in g["inputs"]]
    return "\n".join([
        f"* {gate} static leakage, inputs {combo} ({C.TECH})",
        f".include {include}",
        C.SPICE_OPTIONS,
        C.SOLVER_OPTIONS,
        spice.param_lines(nproc, pproc),
        f".temp {cr['temp']:.6f}",
        "",
        *src,
        *G.fet_lines(G.sized_fets(gate, widths)),
        ".nodeset " + " ".join(f"v({n})={lv * vdd:.6f}"
                               for n, lv in G.logic_levels(gate, combo).items()),
        "",
        ".control",
        "set numdgt=12",
        "op",
        "print " + " ".join(probes),
        ".endc",
        ".end",
        "",
    ])


def simulate(job, corners=CORNERS, widths=None):
    gate, combo, ci = job
    cr = corners.iloc[ci]
    vals = dict(spice.parse_prints(spice.run(gate_netlist(gate, combo, cr, spice.PARAM_MODEL, widths))))
    g = G.GATES[gate]
    row = {"gate": gate, "combo": combo, "corner": ci, **cr.to_dict()}
    row["v_out"] = vals.get("v(out)", np.nan)
    for n in ("x", "y", "n1"):
        row[f"v_{n}"] = vals.get(f"v({n})", np.nan)
    row["i_vdd_src"] = vals.get("i(vdd)", np.nan)
    i_vdd = -row["i_vdd_src"]
    i_in = 0.0
    for inp, bit in zip(g["inputs"], combo):
        row[f"i_{inp}_src"] = vals.get(f"i(v{inp})", np.nan)
        if bit == "1":
            i_in -= row[f"i_{inp}_src"]
    row["i_vdd_spice"] = i_vdd
    row["i_in_spice"] = i_in
    row["leak_spice"] = i_vdd + i_in
    return row


def main():
    jobs = [(g, c, ci) for g in G.GATES for c in G.input_combos(g) for ci in range(len(CORNERS))]
    with ThreadPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(simulate, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULT_DIR / "gate_spice.csv", index=False)
    df = pd.read_csv(C.RESULT_DIR / "gate_spice.csv", dtype={"combo": str})
    CORNERS.to_csv(C.RESULT_DIR / "corners.csv", index_label="corner")
    for gate in G.GATES:   # example netlists (deliverable), corner 0
        combo = G.input_combos(gate)[0]
        (C.NETLIST_DIR / f"gate_{gate}.cir").write_text(
            gate_netlist(gate, combo, CORNERS.iloc[0], spice.PARAM_MODEL.name))
    print(df.groupby(["gate", "combo"])[["v_out", "leak_spice"]].median().to_string())
    print("failed rows:", int(df["leak_spice"].isna().sum()))


if __name__ == "__main__":
    main()
