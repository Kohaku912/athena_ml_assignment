"""Forecasting models: Ridge, gradient boosting and conformal intervals.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def make_ridge(alpha: float):
    """Standardised Ridge regression on delta-OT features."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def make_gbm(params: dict, quantile: float | None = None):
    """Histogram gradient boosting; a quantile model when `quantile` is given."""
    kw = {
        "max_iter": 300,
        "l2_regularization": 1.0,
        "early_stopping": False,
        "random_state": C.SEED,
    }
    kw.update(params)
    if quantile is not None:
        return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **kw)
    return HistGradientBoostingRegressor(loss="squared_error", **kw)


def conformal_quantile(scores, alpha: float) -> float:
    """Exact split-conformal order statistic: ceil((n + 1)(1 - alpha))-th smallest score."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        raise ValueError(f"{n} calibration scores cannot give {1 - alpha:.0%} coverage")
    return float(scores[k - 1])


def fit_predict_cqr(X_tr, y_tr, X_cal, y_cal, X_test, params: dict, alpha: float = C.INTERVAL_ALPHA):
    """Fit quantile GBMs on train rows, conformalise on calibration rows, predict on test.

    Returns (lo_raw, hi_raw, lo_cqr, hi_cqr, q).
    """
    qparams = {**params, "max_iter": 150}
    lo = make_gbm(qparams, quantile=alpha / 2).fit(X_tr, y_tr)
    hi = make_gbm(qparams, quantile=1 - alpha / 2).fit(X_tr, y_tr)
    raw_lo, raw_hi = lo.predict(X_test), hi.predict(X_test)
    cal_lo, cal_hi = lo.predict(X_cal), hi.predict(X_cal)
    scores = np.maximum(cal_lo - y_cal, y_cal - cal_hi)
    q = conformal_quantile(scores, alpha)
    return raw_lo, raw_hi, raw_lo - q, raw_hi + q, q
