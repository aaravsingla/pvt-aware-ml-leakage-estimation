"""Random draws of supply, temperature, width, terminal voltages and process corners."""
import numpy as np

import config as C
import spice

NOMINAL = spice.nominal_params()


def draw_process(rng, dev, n):
    """n independent draws of the 5 process parameters for device 'n' or 'p'."""
    nom = NOMINAL[dev]
    return {k: rng.uniform(1 - C.PROC_TOL, 1 + C.PROC_TOL, n) * nom[k] for k in C.PROC_PARAMS}


def draw_vdd(rng, n):
    return rng.uniform(C.VDD_NOM * (1 - C.VDD_TOL), C.VDD_NOM * (1 + C.VDD_TOL), n)


def draw_temp(rng, n):
    return rng.uniform(*C.TEMP_RANGE, n)


def bias_for_case(case, vdd):
    """Fixed (vg, vb) of a case, spec section 4."""
    zero = np.zeros_like(vdd)
    return {
        "nmos_on": (vdd, zero),
        "nmos_off": (zero, zero),
        "pmos_on": (zero, vdd),
        "pmos_off": (vdd, vdd),
    }[case]


def corners(n=C.N_CORNERS, seed=C.SEED_CORNERS):
    """Shared PVT corners for Parts B and C: one VDD/T draw, one NMOS draw and
    one PMOS draw per corner."""
    rng = np.random.default_rng(seed)
    out = {"vdd": draw_vdd(rng, n), "temp": draw_temp(rng, n)}
    for dev in ("n", "p"):
        for k, v in draw_process(rng, dev, n).items():
            out[f"{dev}_{k}"] = v
    return out
