"""Part A, step 1: simulate single NMOS/PMOS transistors at random PVT/bias samples.

Writes data/<case>.csv with columns
    vdd, temp, w, vd, vs, vg, vb, vth0, toxe, ndep, u0, xj, id, ig, is, ib
Also writes data/<case>_boundary.csv (N_BOUNDARY extra near-rail samples, same columns).
Currents are the ngspice voltage-source currents I(Vd), I(Vg), I(Vs), I(Vb)
(positive = current leaving the device terminal into its source), the same
convention as the course's sample database.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config as C
import sampling
import spice

COLS = ["vdd", "temp", "w", "vd", "vs", "vg", "vb"] + C.PROC_PARAMS + ["id", "ig", "is", "ib"]


def transistor_netlist(case, row, include):
    dev = "nmos" if case.startswith("nmos") else "pmos"
    tag = dev[0]
    nproc = dict(sampling.NOMINAL["n"])
    pproc = dict(sampling.NOMINAL["p"])
    (nproc if tag == "n" else pproc).update({k: row[k] for k in C.PROC_PARAMS})
    return f"""* {case.upper()} single-transistor leakage characterisation ({C.TECH})
.include {include}
{C.SPICE_OPTIONS}
{spice.param_lines(nproc, pproc)}
.temp {row['temp']:.6f}

M1 drain gate source body {dev} W={row['w']:.6e} L={C.LMIN:.3e} {C.FET_INSTANCE}
Vd drain  0 {row['vd']:.9f}
Vg gate   0 {row['vg']:.9f}
Vs source 0 {row['vs']:.9f}
Vb body   0 {row['vb']:.9f}

.control
set numdgt=12
op
print i(vd) i(vg) i(vs) i(vb)
.endc
.end
"""


def draw_case(case, n, seed):
    rng = np.random.default_rng(seed)
    vdd = sampling.draw_vdd(rng, n)                 # VDD first: vd, vs depend on it
    df = pd.DataFrame({
        "vdd": vdd,
        "temp": sampling.draw_temp(rng, n),
        "w": rng.uniform(*C.W_RANGE, n),
        "vd": rng.uniform(0, 1, n) * vdd,
        "vs": rng.uniform(0, 1, n) * vdd,
    })
    df["vg"], df["vb"] = sampling.bias_for_case(case, vdd)
    for k, v in sampling.draw_process(rng, case[0], n).items():
        df[k] = v
    return df


def near_rail(rng, vdd):
    """vd or vs for the boundary set: near 0, near VDD (offset 10 nV..5 % of VDD) or uniform."""
    n = len(vdd)
    kind = rng.choice(3, size=n, p=C.RAIL_MIX)
    off = vdd * 10 ** rng.uniform(-8, np.log10(0.05), n)
    return np.where(kind == 0, off, np.where(kind == 1, vdd - off, rng.uniform(0, 1, n) * vdd))


def draw_case_boundary(case, n, seed):
    df = draw_case(case, n, seed)
    rng = np.random.default_rng(seed + 100)
    df["vd"] = near_rail(rng, df["vdd"].to_numpy())
    df["vs"] = near_rail(rng, df["vdd"].to_numpy())
    return df


def simulate(case, row):
    out = spice.parse_prints(spice.run(transistor_netlist(case, row, spice.PARAM_MODEL)))
    vals = dict(out)
    try:
        return [vals["i(vd)"], vals["i(vg)"], vals["i(vs)"], vals["i(vb)"]]
    except KeyError:
        return [np.nan] * 4


def main(n=C.N_SAMPLES, boundary=False):
    for i, case in enumerate(C.CASES):
        if boundary:
            df = draw_case_boundary(case, C.N_BOUNDARY, C.SEED_DATA + 10 + i)
        else:
            df = draw_case(case, n, C.SEED_DATA + i)
        rows = df.to_dict("records")
        with ThreadPoolExecutor(max_workers=10) as ex:
            res = list(ex.map(lambda r: simulate(case, r), rows))
        df[["id", "ig", "is", "ib"]] = np.array(res)
        bad = df[["id", "ig", "is", "ib"]].isna().any(axis=1).sum()
        if boundary:
            df[COLS].to_csv(C.DATA_DIR / f"{case}_boundary.csv", index=False)
        else:
            df[COLS].to_csv(C.DATA_DIR / f"{case}.csv", index=False)
            # example netlist deliverable (relative include, first sample)
            (C.NETLIST_DIR / f"{case}.cir").write_text(
                transistor_netlist(case, rows[0], spice.PARAM_MODEL.name))
        print(f"{case}: {len(df)} samples, {bad} failed", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--no-boundary"]
    n = int(args[0]) if args else C.N_SAMPLES
    main(n)                                   # spec dataset: uniform draws
    if "--no-boundary" not in sys.argv:
        main(boundary=True)                   # extra near-rail training set
