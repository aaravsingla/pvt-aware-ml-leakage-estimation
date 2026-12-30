"""Export the single-transistor datasets in the layout of the course slides'
"Sample_Database for Single_4MOS" (slide 4).

Slide columns (left to right):
    temper, pvdd | process parameters | lg, nfin | vd, vg, vs, vb | idrain, igate, isource, ibulk, leakage current

Mapping from this project's CSVs (data/<case>.csv):
    temper = temp (deg C)             pvdd  = vdd (V)
    process parameters = vth0, toxe, ndep, u0, xj  (this card's five varied BSIM4 parameters;
                         the slide's sample is a FinFET card with other parameter names)
    lg = L (m, fixed at 45 nm)        wg    = W (m)   (replaces the slide's nfin: planar BSIM4)
    vd, vg, vs, vb = terminal voltages (V), in the slide's order (vg before vs)
    idrain, igate, isource, ibulk = ngspice I(Vd), I(Vg), I(Vs), I(Vb)
    leakage_current = left EMPTY on purpose. The slide shows this last column but does not define it.
                      In the slide's NFET_ON rows (Vd = Vs = 0) it equals -idrain, i.e. (Ig + Ib) / 2,
                      so it is not an obvious total-leakage definition; fill it once the TA says what it is.

Files written to data/sample_database/:
    nfet_on.csv  nfet_off.csv  pfet_on.csv  pfet_off.csv            (the 10,000-row spec datasets)
    <same>_nearrail.csv                                              (the 5,000-row near-rail extras)
Row order and values are identical to data/<case>.csv (checked below)."""
import numpy as np
import pandas as pd

import config as C

OUT = C.DATA_DIR / "sample_database"
OUT.mkdir(exist_ok=True)
NAMES = {"nmos_on": "nfet_on", "nmos_off": "nfet_off", "pmos_on": "pfet_on", "pmos_off": "pfet_off"}
COLUMNS = (["temper", "pvdd"] + C.PROC_PARAMS + ["lg", "wg", "vd", "vg", "vs", "vb",
           "idrain", "igate", "isource", "ibulk", "leakage_current"])


def convert(df):
    out = pd.DataFrame({
        "temper": df["temp"], "pvdd": df["vdd"],
        **{p: df[p] for p in C.PROC_PARAMS},
        "lg": C.LMIN, "wg": df["w"],
        "vd": df["vd"], "vg": df["vg"], "vs": df["vs"], "vb": df["vb"],
        "idrain": df["id"], "igate": df["ig"], "isource": df["is"], "ibulk": df["ib"],
        "leakage_current": np.nan})
    return out[COLUMNS]


def main():
    for case, name in NAMES.items():
        for suffix in ("", "_boundary"):
            src = pd.read_csv(C.DATA_DIR / f"{case}{suffix}.csv")
            dst = convert(src)
            path = OUT / f"{name}{'_nearrail' if suffix else ''}.csv"
            dst.to_csv(path, index=False, float_format="%.12e")
            # round trip: re-read the exported file and compare with the source, column by column
            back = pd.read_csv(path)
            assert list(back.columns) == COLUMNS and len(back) == len(src)
            for new, old in (("temper", "temp"), ("pvdd", "vdd"), ("wg", "w"), ("vd", "vd"),
                             ("vg", "vg"), ("vs", "vs"), ("vb", "vb"), ("idrain", "id"),
                             ("igate", "ig"), ("isource", "is"), ("ibulk", "ib"),
                             *[(p, p) for p in C.PROC_PARAMS]):
                a, b = back[new].to_numpy(), src[old].to_numpy()
                assert np.allclose(a, b, rtol=1e-11, atol=0), (path.name, new)
            assert back["leakage_current"].isna().all()
            print(f"{path.name:24s} {len(back):6d} rows  ok")


if __name__ == "__main__":
    main()
