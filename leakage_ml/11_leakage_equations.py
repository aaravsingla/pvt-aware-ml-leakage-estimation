"""Write results/leakage_equations.md: the gates' leakage in the slides' per-device form
(slide 15, "Leakage estimation equations: example_AND2"):

    when "00" => Leakage = sum over devices of Isub(...) + Igate(...) + Ibody(...)

For every gate and input pattern it lists each transistor, whether it is ON or OFF, its terminal
voltages (symbolic: Vdd, 0, the stack node x / y, the output and n1 at their logic level) and which
terms apply: Isub for an OFF device's channel, Igate and Ibody for every device.
It also checks the component sum against SPICE using results/gate_ml.csv, and says plainly where that
sum is not the leakage.

Reads gates.py, config.py and results/gate_ml.csv (run 05_gate_ml.py first); no SPICE, no ML runs."""
import numpy as np
import pandas as pd

import config as C
import gates as G

NMOS_ON = lambda vg, vdd: vg > vdd / 2


def node_label(node, inputs_bits, levels):
    if node == "vdd":
        return "Vdd"
    if node == "0":
        return "0"
    if node in inputs_bits:
        return "Vdd" if inputs_bits[node] else "0"
    if node in levels:                       # output / n1 sit within ~1e-8 V of their logic level
        return "Vdd" if levels[node] else "0"
    return node                              # stack node x / y: solved intermediate-node voltage


def device_lines(gate, combo):
    g = G.GATES[gate]
    bits = {i: int(b) for i, b in zip(g["inputs"], combo)}
    levels = G.logic_levels(gate, combo)
    vals = {**{k: v for k, v in bits.items()}, **levels}      # node -> logic value (stack nodes absent)
    lines = []
    for name, typ, d, gn, s, b, w in g["fets"]:
        vg = vals.get(gn, bits.get(gn))
        on = (vg == 1) if typ == "n" else (vg == 0)
        dn, sn = node_label(d, bits, levels), node_label(s, bits, levels)
        gl = node_label(gn, bits, levels)
        wtxt = f"{w * 1e9:.0f}nm"
        terms = []
        if not on:
            terms.append(f"Isub({typ}mos_off, W={wtxt}, Vd={dn}, Vs={sn}, T)")
        terms.append(f"Igate({typ}mos_{'on' if on else 'off'}, W={wtxt}, Vg={gl}, Vd={dn}, Vs={sn}, T)")
        terms.append(f"Ibody({typ}mos_{'on' if on else 'off'}, W={wtxt}, Vd={dn}, Vs={sn}, T)")
        lines.append((name, typ, "ON" if on else "OFF", terms))
    return lines


def component_check():
    ml = pd.read_csv(C.RESULT_DIR / "gate_ml.csv", dtype={"combo": str})
    ml["ratio"] = (ml["isub_ml"] + ml["igate_ml"] + ml["ibody_ml"]) / ml["leak_spice"]
    return ml.groupby(["gate", "combo"], sort=False)["ratio"].agg(
        median="median", p5=lambda x: x.quantile(0.05), p95=lambda x: x.quantile(0.95))


def main():
    chk = component_check()
    out = ["# Gate leakage in the slides' per-device form", "",
           "Slide 15 writes a gate's leakage per input pattern as a sum of per-device terms,",
           "`Isub(...) + Igate(...) + Ibody(...)`. Below is that form for every gate and pattern of this project.",
           "Each term is one ML model evaluation at that device's terminal voltages and the corner's T and VDD.", "",
           "How the reported leakage is actually computed: the project's four per-transistor models give",
           "Id, Ig, Is, Ib, and the gate leakage is the supply power over VDD,",
           "`I_leak = (1/VDD) * sum_devices [ -(Vd-Vs)*Id - (Vg-Vs)*Ig - (Vb-Vs)*Ib ]` (05_gate_ml.py, `combine`).",
           "The Isub / Igate / Ibody components below are the diagnostic split used in `results/gate_components.csv`:",
           "Isub = min(|Id|, |Is|) of OFF devices, Igate = sum |Ig|, Ibody = sum |Ib|.", "",
           "Terms: Isub only for an OFF device's channel; Igate and Ibody for every device (the slides'",
           "`k*Igate(...)`, `k*Ibody(...)` multipliers are the repeated identical devices, listed one by one here).",
           "x / y = stack intermediate node (solved by SPICE, or by KCL in the standalone mode);",
           "out / n1 are at their logic level to within ~1e-8 V.", "",
           "## Component sum vs SPICE (3,600 gate rows, spec method)", "",
           "Ratio = (Isub + Igate + Ibody) / SPICE leakage. It is close to 1 except when two OFF devices sit in",
           "series (NAND2 '00', NOR2 '11', and the AND2 '00' / OR2 '11' that contain them): the stack carries one",
           "current, but the Isub component counts it once per OFF device, so the sum over-counts. The reported",
           "leakage (power form) does not have this problem; only the component split does.", "",
           "| Gate | Inputs | median | p5 | p95 |", "|---|---|---|---|---|"]
    for (gate, combo), r in chk.iterrows():
        out.append(f"| {gate} | {combo} | {r['median']:.3f} | {r['p5']:.3f} | {r['p95']:.3f} |")
    out += ["", "## Per-device terms", ""]
    for gate in G.GATES:
        for combo in G.input_combos(gate):
            out += [f"### {gate}, inputs \"{combo}\"", "", "```",
                    f"when \"{combo}\" => Leakage ="]
            for name, typ, state, terms in device_lines(gate, combo):
                out.append(f"  // {name} ({typ}mos, {state})")
                out += [f"  + {t}" for t in terms]
            out += ["```", ""]
    (C.RESULT_DIR / "leakage_equations.md").write_text("\n".join(out))
    print("wrote", C.RESULT_DIR / "leakage_equations.md", f"({len(out)} lines)")


if __name__ == "__main__":
    main()
