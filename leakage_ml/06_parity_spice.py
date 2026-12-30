"""Part C, step 6: SPICE reference for the complete 8-bit parity checker netlist,
all 512 input vectors at the same 200 corners as Part B.

One netlist per corner; its .control block re-biases the 9 inputs with `alter`
and runs an operating point for each vector. Writes results/parity_spice.csv."""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import config as C
import parity as P
import spice

CORNERS = pd.read_csv(C.RESULT_DIR / "corners.csv", index_col="corner")


def parity_netlist(cr, include, vectors):
    vdd = cr["vdd"]
    nproc = {k: cr[f"n_{k}"] for k in C.PROC_PARAMS}
    pproc = {k: cr[f"p_{k}"] for k in C.PROC_PARAMS}
    probes = "print v(err) i(vdd) " + " ".join(f"i(v{i})" for i in P.INPUTS)
    ctrl = ["set numdgt=12"]
    for vec in vectors:
        ctrl += [f"alter v{i} = {vdd if b == '1' else 0.0:.9f}" for i, b in zip(P.INPUTS, vec)]
        ctrl += ["op", probes]
    return "\n".join([
        f"* 8-bit parity checker (d0..d7 + p), 32 x NAND2 ({C.TECH})",
        f".include {include}",
        C.SPICE_OPTIONS,
        C.SOLVER_OPTIONS,
        spice.param_lines(nproc, pproc),
        f".temp {cr['temp']:.6f}",
        "",
        f"Vdd vdd 0 {vdd:.9f}",
        *[f"V{i} {i} 0 0" for i in P.INPUTS],
        *P.fet_lines(),
        "",
        ".control", *ctrl, ".endc",
        ".end", "",
    ])


def to_rows(ci, vectors, vals):
    per = 2 + len(P.INPUTS)
    assert len(vals) == per * len(vectors), f"corner {ci}: got {len(vals)} values"
    rows = []
    for k, vec in enumerate(vectors):
        v = vals[k * per:(k + 1) * per]
        i_src = dict(zip(P.INPUTS, v[2:]))
        i_vdd = -v[1]
        i_in = -sum(i_src[i] for i, b in zip(P.INPUTS, vec) if b == "1")
        rows.append({"corner": ci, "vector": vec, "v_err": v[0],
                     "err_logic": P.logic(vec)[0]["err"],
                     "i_vdd_spice": i_vdd, "i_in_spice": i_in, "leak_spice": i_vdd + i_in})
    return rows


def simulate(ci, vectors):
    cr = CORNERS.loc[ci]
    out = spice.run(parity_netlist(cr, spice.PARAM_MODEL, vectors), timeout=1200)
    return to_rows(ci, vectors, [v for _, v in spice.parse_prints(out)])


def resimulate(ci, vec):
    """Standalone run of one vector with every logic net preset by .nodeset (used when the
    swept operating point did not converge)."""
    cr = CORNERS.loc[ci]
    net = parity_netlist(cr, spice.PARAM_MODEL, [vec])
    val, _ = P.logic(vec)
    ns = ".nodeset " + " ".join(f"v({n})={b * cr['vdd']:.6f}" for n, b in val.items()
                                if n not in P.INPUTS)
    net = net.replace("\n.control", f"\n{ns}\n.control")
    return to_rows(ci, [vec], [v for _, v in spice.parse_prints(spice.run(net))])[0]


def is_bad(df):
    """Operating points that cannot be right: wrong output logic level or non-physical leakage."""
    vdd = CORNERS.loc[df["corner"], "vdd"].to_numpy()
    wrong_logic = (df["v_err"] > vdd / 2).astype(int) != df["err_logic"]
    leak = df["leak_spice"]
    return wrong_logic | ~np.isfinite(leak) | (leak <= 0) | (leak > 1e-7)


def repair(df):
    bad = df.index[is_bad(df)]
    for i in bad:
        r = resimulate(int(df.at[i, "corner"]), df.at[i, "vector"])
        for k, v in r.items():
            df.at[i, k] = v
    print(f"re-simulated {len(bad)} non-converged operating points; still bad: {int(is_bad(df).sum())}")
    return df


def main(n_corners=None):
    vectors = P.vectors()
    corners = list(CORNERS.index[:n_corners])
    with ThreadPoolExecutor(max_workers=10) as ex:
        res = list(ex.map(lambda ci: simulate(ci, vectors), corners))
    df = repair(pd.DataFrame([r for rows in res for r in rows]))
    df.to_csv(C.RESULT_DIR / "parity_spice.csv", index=False)
    (C.NETLIST_DIR / "parity_checker.cir").write_text(
        parity_netlist(CORNERS.loc[0], spice.PARAM_MODEL.name, vectors))
    summary(df)


def summary(df):
    vdd = CORNERS.loc[df["corner"], "vdd"].to_numpy()
    logic_ok = ((df["v_err"] > vdd / 2).astype(int) == df["err_logic"]).mean()
    print(f"{len(df)} rows, logic check {logic_ok:.4%}, median leak {df['leak_spice'].median():.3e} A")


if __name__ == "__main__":
    if sys.argv[1:] == ["repair"]:      # fix an existing results file without re-running it all
        path = C.RESULT_DIR / "parity_spice.csv"
        df = repair(pd.read_csv(path, dtype={"vector": str}))
        df.to_csv(path, index=False)
        summary(df)
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
