"""Feature engineering and target transforms shared by training and inference."""
import numpy as np
import pandas as pd

import config as C

K_Q = 8.617333262e-5           # Boltzmann constant / q  (V/K)
RAW = ["vdd", "temp", "w", "vd", "vs"] + C.PROC_PARAMS
TARGETS = ["id", "ig", "is", "ib"]
KNEES = [1e-24, 1e-16, 1e-15]  # asinh knees tried for sign-changing currents (picked on validation)
SCALED_TARGETS = ["id", "is"]  # channel terminals: the EKV-scaled transform is also tried
SCALE_K = 3.0                  # s ~ |I| / 3: inside the log part of asinh, away from the knee


def make_features(df):
    """Physics-motivated inputs: raw draws + terminal biases + thermal-voltage terms."""
    X = df[RAW].copy()
    vg, vb = df["vg"], df["vb"]
    vt = K_Q * (df["temp"] + 273.15)
    X["vds"] = df["vd"] - df["vs"]
    X["vgs"] = vg - df["vs"]
    X["vgd"] = vg - df["vd"]
    X["vbs"] = vb - df["vs"]
    X["vbd"] = vb - df["vd"]
    X["inv_vt"] = 1.0 / vt
    X["vds_vt"] = X["vds"] / vt
    X["tanh_vds"] = np.tanh(X["vds"] / (2 * vt))        # antisymmetric subthreshold Vds factor
    X["vth_vt"] = df["vth0"].abs() / vt                  # exp(-Vth / n vt) exponent
    X["log_w"] = np.log(df["w"])
    X["log_toxe"] = np.log(df["toxe"])
    i, fs, fd = ekv_current(df)
    X["ekv_z"] = np.arcsinh(i / 1e-24)                   # ~ sign * ln|I_ekv|
    X["ekv_lfs"] = np.log(fs + 1e-300)
    X["ekv_lfd"] = np.log(fd + 1e-300)
    return X


def ekv_current(df):
    """Crude EKV channel current (no body effect, fixed slope factor and mobility):
    I = s * (W/L) * 2 n beta vt^2 * (F(Vgs - Vth) - F(Vgd - Vth)),  F(v) = ln^2(1 + e^(v / 2 n vt)),
    with s = +1 for NMOS, -1 for PMOS (voltages mirrored). Smooth, antisymmetric in Vds and
    continuous from subthreshold to strong inversion: used as an input feature and as the
    per-sample scale of the channel-current targets. A PMOS row is recognised by its body
    at VDD. Returns (I, F_source, F_drain)."""
    vt = K_Q * (df["temp"] + 273.15)
    n = 1.5
    s = np.where(df["vb"] > df["vdd"] / 2, -1.0, 1.0)
    vth = df["vth0"].abs()
    fs = np.log1p(np.exp((s * (df["vg"] - df["vs"]) - vth) / (2 * n * vt))) ** 2
    fd = np.log1p(np.exp((s * (df["vg"] - df["vd"]) - vth) / (2 * n * vt))) ** 2
    return s * (df["w"] / C.LMIN) * 2 * n * vt ** 2 * 1e-4 * (fs - fd), fs, fd


class TargetTransform:
    """ln|I| when a terminal current never changes sign in a case, otherwise
    asinh(I / knee) (≈ sign·ln(2|I|/knee) above the knee, linear through zero).
    A larger knee smooths the sign change; a smaller one keeps tiny currents in log scale.

    With scaled=True (channel terminals Id, Is), the knee is per sample instead:
    asinh(I / s(x)) with s = c |I_ekv| / SCALE_K + floor, c fitted on the training data
    (median |I| / |I_ekv| at |Vds| > 50 mV) and floor = typical |I| at Vds ~ 0. The target is
    then O(1) and changes sign smoothly where Vds does, instead of jumping between
    +-ln|I| as the plain asinh does."""

    def __init__(self, y, df=None, knee=KNEES[0], scaled=False):
        y = np.asarray(y, dtype=float)
        pos = np.mean(y > 0)
        self.sign = 1.0 if pos == 1.0 else (-1.0 if pos == 0.0 else 0.0)
        self.knee = knee
        self.scaled = scaled
        if scaled:
            self.sign = 0.0
            vds = np.abs(df["vd"] - df["vs"]).to_numpy()
            ie = np.abs(ekv_current(df)[0].to_numpy())
            self.c = np.median(np.abs(y[vds > 0.05]) / ie[vds > 0.05])
            tiny = vds < 1e-4
            self.floor = np.median(np.abs(y[tiny])) if tiny.sum() >= 20 else np.percentile(np.abs(y), 1)

    def describe(self):
        if self.scaled:
            return "asinh(I/s_ekv)"
        return "ln|I|" if self.sign else f"asinh(I/{self.knee:g})"

    def scale(self, df):
        return self.c * np.abs(ekv_current(df)[0].to_numpy()) / SCALE_K + self.floor

    def fwd(self, y, df):
        y = np.asarray(y, dtype=float)
        if self.scaled:
            return np.arcsinh(y / self.scale(df))
        if self.sign:
            return np.log(np.abs(y))
        return np.arcsinh(y / self.knee)

    def inv(self, z, df):
        z = np.asarray(z, dtype=float)
        if self.scaled:
            return np.sinh(z) * self.scale(df)
        if self.sign:
            return self.sign * np.exp(z)
        return np.sinh(z) * self.knee


def rel_err(pred, true):
    return np.abs(pred - true) / np.abs(true)


def split_indices(n, seed=C.SEED_SPLIT, frac=C.SPLIT):
    idx = np.random.default_rng(seed).permutation(n)
    a = int(round(frac[0] * n))
    b = a + int(round(frac[1] * n))
    return idx[:a], idx[a:b], idx[b:]


def load_case(case, boundary=False):
    return pd.read_csv(C.DATA_DIR / f"{case}{'_boundary' if boundary else ''}.csv")
