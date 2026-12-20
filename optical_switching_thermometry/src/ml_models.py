"""Does machine learning add anything over the physics rules? A fair test (no design point in both training and test sets).

Task
----
Predict the 95th-percentile routing-induced temperature error of a design point
(architecture, stages s, coupler error sigma_k, chip correlation rho, loaded Q) from the
Monte Carlo summary (data/processed/mc_design_summary.csv). Target: log10(err_p95 / K).

Models
------
phys     : analytic bound from rule M4 with the ensemble-average leak amplitude
           A_est = s * 2 sigma_k / sqrt(pi)     (os, is; first order)
           A_est = s * 2 sigma_k^2             (ds; second order)
           err ~ A_est * Gamma / (2 c S), then ONE fitted offset in log space ("phys+1").
lr       : linear regression on standardised log-features.
rf       : random forest.
svr      : support-vector regression (RBF kernel).
mlp      : multilayer perceptron (sklearn), early-stopped.
hybrid   : random forest on the residual of phys+1 (physics-informed ML).

Splits (no design point is ever in both train and test)
-------------------------------------------------------
interp   : 5-fold cross-validation over design points (shuffled, grouped by design point).
extrap_s : train on s <= 5 (n <= 32 ports), test on s = 6 (n = 64): "does it predict a larger network?"
extrap_sk: train on sigma_k <= 0.05, test on sigma_k = 0.08: "does it predict worse fabrication?"
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

C_PEAK = 0.9685  # drop-port peak field transmission of the default ring (elements.Ring)


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({
        "is_os": (df.arch == "os").astype(float),
        "is_is": (df.arch == "is").astype(float),
        "is_ds": (df.arch == "ds").astype(float),
        "s": df.s.astype(float),
        "log_sigma_k": np.log10(df.sigma_k),
        "rho": df.rho.astype(float),
        "log_q": np.log10(df.q_loaded),
    })
    return X


def phys_estimate(df: pd.DataFrame) -> np.ndarray:
    sk = df.sigma_k.values
    A = np.where(df.arch.values == "ds", df.s.values * 2 * sk ** 2, df.s.values * 2 * sk / np.sqrt(np.pi))
    return np.log10(A * df.gamma_um.values / (2 * C_PEAK) / df.S_um_K.values)


def target(df):
    return np.log10(df.err_p95_K.values)


class PhysPlusOne:
    """log10 err = phys_estimate + b (b fitted on the training set)."""
    def fit(self, df, y):
        self.b = float(np.mean(y - phys_estimate(df))); return self
    def predict(self, df):
        return phys_estimate(df) + self.b


class Hybrid:
    def __init__(self, seed=0):
        self.base = PhysPlusOne()
        self.rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed)
    def fit(self, df, y):
        self.base.fit(df, y)
        self.rf.fit(features(df), y - self.base.predict(df)); return self
    def predict(self, df):
        return self.base.predict(df) + self.rf.predict(features(df))


class Wrapped:
    def __init__(self, est):
        self.est = est
    def fit(self, df, y):
        self.est.fit(features(df), y); return self
    def predict(self, df):
        return self.est.predict(features(df))


def make_models(seed=0):
    return {
        "phys+1": PhysPlusOne(),
        "lr": Wrapped(make_pipeline(StandardScaler(), LinearRegression())),
        "rf": Wrapped(RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed)),
        "svr": Wrapped(make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.05, gamma="scale"))),
        "mlp": Wrapped(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-3,
                        learning_rate_init=3e-3, max_iter=3000, early_stopping=True, validation_fraction=0.15,
                        n_iter_no_change=50, random_state=seed))),
        "hybrid": Hybrid(seed),
    }


def scores(y, p):
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                R2=r2_score(y, p))


def splits(df):
    groups = df.config_id.values
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(df, groups=groups)):
        yield "interp", k, tr, te
    tr = np.where(df.s <= 5)[0]; te = np.where(df.s == 6)[0]
    yield "extrap_s", 0, tr, te
    tr = np.where(df.sigma_k <= 0.05)[0]; te = np.where(df.sigma_k == 0.08)[0]
    yield "extrap_sk", 0, tr, te


def evaluate_all(df: pd.DataFrame, seed=0):
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    y = target(df)
    rows, preds = [], []
    for split, fold, tr, te in splits(df):
        for name, m in make_models(seed).items():
            m.fit(df.iloc[tr], y[tr])
            p = m.predict(df.iloc[te])
            rows.append(dict(split=split, fold=fold, model=name, n_train=len(tr), n_test=len(te), **scores(y[te], p)))
            preds.append(pd.DataFrame(dict(split=split, fold=fold, model=name, config_id=df.config_id.values[te],
                                           y_true=y[te], y_pred=p)))
    res = pd.DataFrame(rows)
    summary = res.groupby(["split", "model"])[["MAE", "RMSE", "R2"]].mean().reset_index()
    return res, summary, pd.concat(preds, ignore_index=True)


def mlp_learning_curve(df: pd.DataFrame, seed=0, epochs=600):
    """Train/validation loss per epoch for the MLP (manual partial_fit loop), for the figure."""
    df = df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    ids = df.config_id.unique(); rng.shuffle(ids)
    val_ids = set(ids[: len(ids) // 5])
    va = df.config_id.isin(val_ids).values
    sc = StandardScaler().fit(features(df[~va]))
    Xtr, Xva = sc.transform(features(df[~va])), sc.transform(features(df[va]))
    ytr, yva = target(df[~va]), target(df[va])
    m = MLPRegressor(hidden_layer_sizes=(32, 32), alpha=1e-3, learning_rate_init=3e-3, random_state=seed,
                     batch_size=32)
    tr_loss, va_loss = [], []
    for _ in range(epochs):
        m.partial_fit(Xtr, ytr)
        tr_loss.append(mean_squared_error(ytr, m.predict(Xtr)))
        va_loss.append(mean_squared_error(yva, m.predict(Xva)))
    return np.array(tr_loss), np.array(va_loss)
