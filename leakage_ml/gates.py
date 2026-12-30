"""Static CMOS gate descriptions shared by the SPICE netlists (Parts B, C) and the
ML composition. Each transistor is (name, type, drain, gate, source, body, W).
Node names: 'vdd', '0', inputs 'a'/'b', output 'out', NAND stack node 'x',
NOR stack node 'y', and 'n1' for the NAND2/NOR2 output inside AND2/OR2."""
import itertools

import config as C

_S = C.GATE_SIZES


def _inv(inp, out, tag=""):
    s = _S["INV"]
    return [(f"mp{tag}inv", "p", out, inp, "vdd", "vdd", s["wp"]),
            (f"mn{tag}inv", "n", out, inp, "0", "0", s["wn"])]


def _nand2(a, b, out, x="x"):
    s = _S["NAND2"]
    return [("mpa", "p", out, a, "vdd", "vdd", s["wp"]),
            ("mpb", "p", out, b, "vdd", "vdd", s["wp"]),
            ("mna", "n", out, a, x, "0", s["wn"]),      # A on top (next to output)
            ("mnb", "n", x, b, "0", "0", s["wn"])]      # B at the bottom (next to GND)


def _nor2(a, b, out, y="y"):
    s = _S["NOR2"]
    return [("mpa", "p", y, a, "vdd", "vdd", s["wp"]),   # A at the top (next to VDD)
            ("mpb", "p", out, b, y, "vdd", s["wp"]),     # B next to the output
            ("mna", "n", out, a, "0", "0", s["wn"]),
            ("mnb", "n", out, b, "0", "0", s["wn"])]


GATES = {
    "INV":   {"inputs": ["a"], "fets": _inv("a", "out"), "internal": []},
    "NAND2": {"inputs": ["a", "b"], "fets": _nand2("a", "b", "out"), "internal": ["x"]},
    "NOR2":  {"inputs": ["a", "b"], "fets": _nor2("a", "b", "out"), "internal": ["y"]},
    "AND2":  {"inputs": ["a", "b"], "fets": _nand2("a", "b", "n1") + _inv("n1", "out"),
              "internal": ["x", "n1"]},
    "OR2":   {"inputs": ["a", "b"], "fets": _nor2("a", "b", "n1") + _inv("n1", "out"),
              "internal": ["y", "n1"]},
}


def sized_fets(gate, widths=None):
    """The gate's transistors, with W replaced by widths[name] where given."""
    widths = widths or {}
    return [f[:6] + (widths.get(f[0], f[6]),) for f in GATES[gate]["fets"]]


def logic_levels(gate, combo):
    """Logic value (0/1) of the output and of n1 for a gate and input combo."""
    a = int(combo[0])
    b = int(combo[1]) if len(combo) > 1 else 0
    return {
        "INV": {"out": 1 - a},
        "NAND2": {"out": 1 - (a & b)},
        "NOR2": {"out": 1 - (a | b)},
        "AND2": {"n1": 1 - (a & b), "out": a & b},
        "OR2": {"n1": 1 - (a | b), "out": a | b},
    }[gate]


def input_combos(gate):
    n = len(GATES[gate]["inputs"])
    return ["".join(bits) for bits in itertools.product("01", repeat=n)]


def fet_lines(fets, prefix=""):
    lines = []
    for name, typ, d, g, s, b, w in fets:
        nodes = [prefix + n if n not in ("vdd", "0") else n for n in (d, g, s, b)]
        lines.append(f"{prefix}{name} {' '.join(nodes)} {typ}mos W={w:.3e} L={C.LMIN:.3e} {C.FET_INSTANCE}")
    return lines


def leakage_from_terminals(term_currents, gate, combo):
    """Gate leakage from per-terminal currents (ngspice source convention:
    current leaving the device terminal). Leakage = current delivered by the
    VDD supply + current delivered by inputs held at logic 1.

    term_currents: {(fet_name, 'd'|'g'|'s'|'b'): current}
    Returns (i_leak, i_vdd, i_in_high)."""
    g = GATES[gate]
    high = {inp for inp, bit in zip(g["inputs"], combo) if bit == "1"}
    i_vdd = 0.0
    i_in = 0.0
    for name, _typ, d, gn, s, b, _w in g["fets"]:
        for term, node in zip("dgsb", (d, gn, s, b)):
            if node == "vdd":
                i_vdd -= term_currents[(name, term)]
            elif node in high:
                i_in -= term_currents[(name, term)]
    return i_vdd + i_in, i_vdd, i_in
