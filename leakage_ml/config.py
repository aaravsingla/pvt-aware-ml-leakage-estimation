"""Project-wide settings. Every script imports from here so a single edit
changes the whole flow (model file, supply, sizes, seeds)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT.parent / "models" / "45nm_LP.pm"   # assigned by TA

# Assignment
TECH = "45nm_LP"
VDD_NOM = 0.9            # V, assigned by TA (model header says 1.1 V; TA value wins)
LMIN = 45e-9             # channel length = feature size, fixed
TEST_CIRCUIT = "8-bit parity checker (8 data bits + 1 parity bit)"

# Sampling ranges (spec section 4)
VDD_TOL = 0.10           # VDD uniform in VDD_NOM*(1 +- 0.10)
TEMP_RANGE = (-40.0, 125.0)
W_RANGE = (1 * LMIN, 8 * LMIN)
PROC_PARAMS = ["vth0", "toxe", "ndep", "u0", "xj"]
PROC_TOL = 0.10          # each process parameter uniform in nominal +- 10 %

# Simulator options required by the spec for every netlist
SPICE_OPTIONS = ".options gmin=1e-18 abstol=1e-18 reltol=1e-6 vntol=1e-9"
# Gate/circuit netlists only: extra DC iterations (used with a logic-level .nodeset)
SOLVER_OPTIONS = ".options itl1=500"
# Instance parameters on every MOSFET. The PTM card enables the gate-resistance and
# substrate-resistance networks (rgatemod=1, rbodymod=1); they carry no DC physics but
# add ~1 S conductances next to ~1e-13 S leakage paths, which makes the DC matrix
# ill-conditioned (noise in tiny terminal currents, false convergence in gates).
FET_INSTANCE = "rgatemod=0 rbodymod=0"

# Part A
N_SAMPLES = 10_000
# Extra training samples concentrated where gates operate: drain/source at (or within a
# hair of) the rails, including Vd ~ Vs. Uniform draws almost never land there.
N_BOUNDARY = 5_000
RAIL_MIX = (0.4, 0.4, 0.2)   # P(near 0), P(near VDD), P(uniform) for each of vd, vs
CASES = ["nmos_on", "nmos_off", "pmos_on", "pmos_off"]
SPLIT = (0.70, 0.15, 0.15)

# Parts B / C
N_CORNERS = 200
# Fixed gate sizing chosen by the team (not specified by the TA, who asked for the
# transistor models to cover various W; Part A trains on W = 1-8 x LMIN). L = LMIN everywhere.
# 09_gate_random_w.py checks the gate models at random per-transistor widths.
GATE_SIZES = {
    "INV":   {"wn": 45e-9, "wp": 90e-9},
    "NAND2": {"wn": 90e-9, "wp": 90e-9},
    "NOR2":  {"wn": 45e-9, "wp": 180e-9},
}

# Seeds (one per stage so stages can be re-run independently)
SEED_DATA = 2026
SEED_SPLIT = 42
SEED_MODELS = 7
SEED_CORNERS = 1234

# Output folders
DATA_DIR = ROOT / "data"
NETLIST_DIR = ROOT / "netlists"
MODEL_DIR = ROOT / "saved_models"
RESULT_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
for _d in (DATA_DIR, NETLIST_DIR, MODEL_DIR, RESULT_DIR, FIG_DIR):
    _d.mkdir(exist_ok=True)
