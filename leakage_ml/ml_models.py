"""The four model families and the per-case model bundle (the saved artefact).
Kept in an importable module so saved .joblib files load from any script."""
import lightgbm as lgb
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import config as C
import features as F

KINDS = ["PolyRidge", "RandomForest", "LightGBM", "MLP"]


class Scaled:
    """Standardise the (transformed) target too: helps the MLP and ridge."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, z, Xv=None, zv=None):
        self.mu, self.sd = z.mean(), z.std()
        self.est.fit(X, (z - self.mu) / self.sd)
        return self

    def predict(self, X):
        return self.est.predict(X) * self.sd + self.mu


class LGBM:
    """LightGBM with early stopping on the validation set."""

    def __init__(self, **kw):
        self.kw = kw

    def fit(self, X, z, Xv=None, zv=None):
        self.m = lgb.LGBMRegressor(**self.kw)
        self.m.fit(X, z, eval_set=[(Xv, zv)],
                   callbacks=[lgb.early_stopping(200, verbose=False)])
        return self

    def predict(self, X):
        return self.m.predict(X)


def make_model(kind, seed=None):
    s = C.SEED_MODELS if seed is None else seed
    if kind == "PolyRidge":
        return Scaled(make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(),
                                    RidgeCV(alphas=np.logspace(-8, 2, 21))))
    if kind == "RandomForest":
        return Scaled(RandomForestRegressor(n_estimators=400, min_samples_leaf=1,
                                            max_features=0.6, n_jobs=3, random_state=s))
    if kind == "LightGBM":
        return LGBM(n_estimators=20000, learning_rate=0.02, num_leaves=31,
                    min_child_samples=10, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1e-3, random_state=s, verbose=-1,
                    n_jobs=3)
    if kind == "MLP":
        return Scaled(make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(128, 128, 128), activation="tanh", solver="lbfgs",
            max_iter=6000, tol=1e-10, alpha=1e-6, random_state=s)))
    raise ValueError(kind)


class SeedEnsemble:
    """Average (in transformed-target space) of the same model trained with several seeds."""

    def __init__(self, members):
        self.members = members

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


class CaseModel:
    """Bundle of per-terminal regressors for one case (NMOS/PMOS, ON/OFF)."""

    def __init__(self, kind):
        self.kind = kind
        self.models, self.tf = {}, {}

    def fit(self, tr, va, n_jobs=1):
        """tr, va: dataframes with the dataset columns (inputs and the four currents).
        n_jobs > 1 fits the (terminal, transform) candidates in parallel processes."""
        Xtr, Xva = F.make_features(tr), F.make_features(va)
        jobs = []
        for t in F.TARGETS:
            # candidate transforms, chosen on validation: the asinh knee for sign-changing
            # currents, and the EKV-scaled form for the channel terminals
            ytr = tr[t].to_numpy()
            plain = F.TargetTransform(ytr)
            jobs += [(t, F.TargetTransform(ytr, knee=k))
                     for k in (F.KNEES if plain.sign == 0 else F.KNEES[:1])]
            if t in F.SCALED_TARGETS:
                jobs.append((t, F.TargetTransform(ytr, tr, scaled=True)))

        def one(t, tf):
            yva = va[t].to_numpy()
            m = make_model(self.kind).fit(Xtr, tf.fwd(tr[t].to_numpy(), tr), Xva, tf.fwd(yva, va))
            e = F.rel_err(tf.inv(m.predict(Xva), va), yva)
            return np.sqrt(np.median(e) * np.percentile(e, 95)), m

        fits = Parallel(n_jobs=n_jobs)(delayed(one)(t, tf) for t, tf in jobs)
        best = {}
        for (t, tf), (score, m) in zip(jobs, fits):
            if t not in best or score < best[t][0]:
                best[t] = (score, tf, m)
        for t, (_, tf, m) in best.items():
            self.tf[t], self.models[t] = tf, m
        return self

    def predict_df(self, df):
        """Terminal currents (ngspice source convention) for rows with the dataset columns."""
        X = F.make_features(df)
        return pd.DataFrame({t: self.tf[t].inv(self.models[t].predict(X), df) for t in F.TARGETS},
                            index=df.index)
