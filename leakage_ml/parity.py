"""8-bit parity checker (8 data bits d0..d7 + parity bit p, 9 inputs).
err = d0 ^ d1 ^ ... ^ d7 ^ p  (1 = parity error for an even-parity code).

Built as a balanced tree of 8 XOR2 cells, each XOR2 made of 4 NAND2 gates:
    n1 = NAND(a, b); n2 = NAND(a, n1); n3 = NAND(b, n1); out = NAND(n2, n3)
so the circuit is 32 NAND2 instances (128 transistors) using only Part B gates."""
import itertools

import config as C
import gates as G

INPUTS = [f"d{i}" for i in range(8)] + ["p"]
OUTPUT = "err"

# XOR tree: (name, in_a, in_b, out)
XORS = [
    ("x0", "d0", "d1", "s0"), ("x1", "d2", "d3", "s1"),
    ("x2", "d4", "d5", "s2"), ("x3", "d6", "d7", "s3"),
    ("x4", "s0", "s1", "s4"), ("x5", "s2", "s3", "s5"),
    ("x6", "s4", "s5", "s6"),
    ("x7", "s6", "p", OUTPUT),
]


def nand_instances():
    """[(inst, 'NAND2', in_a, in_b, out)] for the whole circuit."""
    inst = []
    for name, a, b, out in XORS:
        inst += [
            (f"{name}_g1", "NAND2", a, b, f"{name}_n1"),
            (f"{name}_g2", "NAND2", a, f"{name}_n1", f"{name}_n2"),
            (f"{name}_g3", "NAND2", b, f"{name}_n1", f"{name}_n3"),
            (f"{name}_g4", "NAND2", f"{name}_n2", f"{name}_n3", out),
        ]
    return inst


INSTANCES = nand_instances()


def vectors():
    """All 512 input vectors as strings ordered d0..d7,p."""
    return ["".join(v) for v in itertools.product("01", repeat=len(INPUTS))]


def logic(vector):
    """Logic value of every net and the input combo seen by every NAND2 instance."""
    val = dict(zip(INPUTS, (int(c) for c in vector)))
    combos = {}
    for inst, _gate, a, b, out in INSTANCES:   # instances are in topological order
        combos[inst] = f"{val[a]}{val[b]}"
        val[out] = 1 - (val[a] & val[b])
    return val, combos


def fet_lines():
    lines = []
    for inst, gate, a, b, out in INSTANCES:
        x = f"{inst}_x"
        for name, typ, d, g, s, bd, w in G.GATES[gate]["fets"]:
            m = {"a": a, "b": b, "out": out, "x": x}
            d, g, s = (m.get(n, n) for n in (d, g, s))
            lines.append(f"m{inst}_{name} {d} {g} {s} {bd} {typ}mos W={w:.3e} L={C.LMIN:.3e} {C.FET_INSTANCE}")
    return lines
