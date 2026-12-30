"""Section 4 live demo: one gate at one PVT corner, SPICE vs ML, in a few seconds.

Uses exactly the same code as 04_gate_spice.py (SPICE) and 05_gate_ml.py (ML: spec method
and standalone extension); it only runs a handful of cases instead of 18 x 200.
Writes nothing to results/ or figures/.

Examples
  python section4_demo.py NAND2                       # all 4 input combos, corner 0
  python section4_demo.py NOR2 --combo 11 --corner 57 # one of the 200 shared corners
  python section4_demo.py AND2 --vdd 0.85 --temp 100  # custom VDD/T, nominal process
  python section4_demo.py INV --temp 125 --wn 90 --wp 180   # custom widths in nm
"""
import argparse

import pandas as pd

import gates as G
import sampling

gs = __import__("04_gate_spice")
gm = __import__("05_gate_ml")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gate", choices=list(G.GATES))
    ap.add_argument("--combo", help="input pattern, e.g. 01 (default: all)")
    ap.add_argument("--corner", type=int, default=0, help="index 0-199 into results/corners.csv")
    ap.add_argument("--vdd", type=float, help="override VDD (V); with --temp uses nominal process")
    ap.add_argument("--temp", type=float, help="override temperature (C)")
    ap.add_argument("--wn", type=float, help="all NMOS widths (nm)")
    ap.add_argument("--wp", type=float, help="all PMOS widths (nm)")
    a = ap.parse_args()

    if a.vdd is not None or a.temp is not None:
        cr = {"vdd": a.vdd if a.vdd is not None else 0.9,
              "temp": a.temp if a.temp is not None else 27.0}
        for dev in ("n", "p"):
            cr.update({f"{dev}_{k}": v for k, v in sampling.NOMINAL[dev].items()
                       if k in gs.C.PROC_PARAMS})
        corners = pd.DataFrame([cr])
        where = f"custom corner: VDD={cr['vdd']} V, T={cr['temp']} C, nominal process"
    else:
        corners = gs.CORNERS.iloc[[a.corner]].reset_index(drop=True)
        r = corners.iloc[0]
        where = f"corner {a.corner}: VDD={r['vdd']:.4f} V, T={r['temp']:.2f} C, random process"

    widths = {}
    for name, typ, *_ in G.GATES[a.gate]["fets"]:
        w = a.wn if typ == "n" else a.wp
        if w is not None:
            widths[name] = w * 1e-9
    combos = [a.combo] if a.combo else G.input_combos(a.gate)
    for c in combos:
        if c not in G.input_combos(a.gate):
            ap.error(f"{a.gate} has combos {G.input_combos(a.gate)}")

    rows = []
    for c in combos:
        row = gs.simulate((a.gate, c, 0), corners, widths or None)
        row.update({f"w_{k}": v for k, v in widths.items()})
        rows.append(row)
    spice_df = pd.DataFrame(rows)

    def predict(volts):
        inst = gm.instances(spice_df, volts)
        return gm.combine(spice_df, inst, gm.predict_ml(inst))

    spec = predict(gm.spice_volts(spice_df))
    sa_volts = gm.ml_volts(spice_df)
    sa = predict(sa_volts)

    print(f"\n{a.gate}  ({where})")
    if widths:
        print("widths (nm):", {k: round(v * 1e9, 1) for k, v in widths.items()})
    stack = "x" if "x" in G.GATES[a.gate]["internal"] else "y" if "y" in G.GATES[a.gate]["internal"] else None
    hdr = f"{'in':>3} {'SPICE pA':>10} {'ML spec pA':>11} {'err':>7} {'ML stand. pA':>13} {'err':>7}"
    if stack:
        hdr += f"  {stack} SPICE / ML (mV)"
    print(hdr)
    for i, r in spice_df.iterrows():
        s, m, n = r["leak_spice"], spec.at[i, "leak_ml_tellegen"], sa.at[i, "leak_ml_tellegen"]
        line = f"{r['combo']:>3} {s*1e12:10.3f} {m*1e12:11.3f} {m/s-1:+7.2%} {n*1e12:13.3f} {n/s-1:+7.2%}"
        if stack:
            line += f"  {r[f'v_{stack}']*1e3:7.2f} / {sa_volts.at[i, stack]*1e3:7.2f}"
        print(line)
    print("\nComponents (ML, spec method), pA:  Isub / Igate / Ibody")
    for i, r in spice_df.iterrows():
        print(f"{r['combo']:>3}  {spec.at[i,'isub_ml']*1e12:8.3f} / {spec.at[i,'igate_ml']*1e12:8.3f}"
              f" / {spec.at[i,'ibody_ml']*1e12:8.4f}")


if __name__ == "__main__":
    main()
