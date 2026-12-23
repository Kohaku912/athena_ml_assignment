"""Evaluation: folds, DM/Holm, alerts and value buffer."""

import numpy as np
import pandas as pd
import pytest

from ettpoc import config as C
from ettpoc.evaluation import (
    bootstrap_proportion_ci,
    buffer_quantile,
    diebold_mariano,
    evaluate_alerts,
    fold_masks,
    holm,
    label_cutoff,
    monthly_folds,
)


def test_monthly_folds_tile_evaluation_year():
    folds = list(monthly_folds())
    assert len(folds) == 12
    assert folds[0][0] == C.EVAL_START
    assert folds[-1][1] == C.EVAL_END
    for (s1, e1), (s2, e2) in zip(folds[:-1], folds[1:]):
        assert e1 == s2


def test_label_cutoff_and_fold_masks():
    delta = pd.Timedelta(hours=24)
    start = pd.Timestamp("2017-07-01")
    cutoff = label_cutoff(start, delta)
    assert cutoff == pd.Timestamp("2017-06-30")
    tt = pd.Series(pd.date_range("2017-06-29", periods=60, freq="h"))
    avail, test = fold_masks(tt, start, pd.Timestamp("2017-08-01"), delta)
    assert tt[avail].max() <= cutoff
    assert not (avail & test).any()


def test_diebold_mariano_and_holm():
    rng = np.random.default_rng(0)
    e = pd.Series(rng.normal(0, 1, 1000))
    stat, p = diebold_mariano(e, e * 1.5, h=1)
    assert stat < 0 and p < 0.001
    stat0, p0 = diebold_mariano(e, e, h=1)
    assert (stat0, p0) == (0.0, 1.0)
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adj[3])


def test_alert_episode_lead_and_false_alarm():
    idx = pd.date_range("2017-07-01", periods=24 * 10, freq="h")
    truth = pd.Series(5.0, index=idx)
    onset = idx[24 * 5]
    truth.loc[onset : onset + pd.Timedelta(hours=5)] = 12.0
    # Forecast issues: one day before onset (useful lead 24 h), one hour before onset,
    # and a false alarm at day 8 issuing a target that is not hot.
    issue = pd.DatetimeIndex([onset - pd.Timedelta(hours=24), onset - pd.Timedelta(hours=1), idx[24 * 8]])
    pred = np.array([11.0, 11.0, 11.0])
    r = evaluate_alerts(issue, pred, truth, threshold=10.0, horizon_h=24, scored_from=truth.index[0])
    assert r["episodes"] == 1
    assert r["recall_early"] == 1.0
    assert r["recall_useful"] == 1.0
    assert r["median_lead_h"] == 24.0
    assert r["alerts"] == 3
    assert r["precision"] == pytest.approx(1 / 3)
    assert r["alarms"] == 3


def test_alert_recall_denominator_includes_unwarned_episode():
    """Regression test for the recall_useful denominator bug: unwarned episodes must count."""
    idx = pd.date_range("2017-07-01", periods=24 * 14, freq="h")
    truth = pd.Series(5.0, index=idx)
    onset1 = idx[24 * 3]
    onset2 = idx[24 * 10]
    truth.loc[onset1 : onset1 + pd.Timedelta(hours=5)] = 12.0
    truth.loc[onset2 : onset2 + pd.Timedelta(hours=5)] = 12.0
    # Warn only the first episode, one day ahead.
    issue = pd.DatetimeIndex([onset1 - pd.Timedelta(hours=24)])
    r = evaluate_alerts(issue, np.array([11.0]), truth, threshold=10.0, horizon_h=24, scored_from=idx[0])
    assert r["episodes"] == 2
    assert r["recall_early"] == pytest.approx(0.5)
    assert r["recall_useful"] == pytest.approx(0.5)
    assert r["recall_early_ci_lo"] <= 0.5 <= r["recall_early_ci_hi"]


def test_alert_useful_lead_default_for_6h_horizon():
    """For a 6 h horizon the useful-lead default is 3 h (not an impossible 12 h)."""
    idx = pd.date_range("2017-07-01", periods=24 * 8, freq="h")
    truth = pd.Series(5.0, index=idx)
    onset = idx[24 * 4]
    truth.loc[onset : onset + pd.Timedelta(hours=5)] = 12.0
    # Alert issued 5 h before onset -> lead 5 h, should be useful for H=6 (threshold 3 h).
    issue = pd.DatetimeIndex([onset - pd.Timedelta(hours=5)])
    r = evaluate_alerts(issue, np.array([11.0]), truth, threshold=10.0, horizon_h=6, scored_from=idx[0])
    assert r["recall_early"] == pytest.approx(1.0)
    assert r["recall_useful"] == pytest.approx(1.0)
    # Alert issued only 2 h before onset -> early but not useful for H=6.
    issue2 = pd.DatetimeIndex([onset - pd.Timedelta(hours=2)])
    r2 = evaluate_alerts(issue2, np.array([11.0]), truth, threshold=10.0, horizon_h=6, scored_from=idx[0])
    assert r2["recall_early"] == pytest.approx(1.0)
    assert r2["recall_useful"] == pytest.approx(0.0)


def test_alert_unknown_truth_is_not_false():
    idx = pd.date_range("2017-07-01", periods=24 * 5, freq="h")
    truth = pd.Series(5.0, index=idx)
    truth.iloc[24 * 3 : 24 * 4] = np.nan
    issue = pd.DatetimeIndex([idx[24 * 3 - 24]])
    r = evaluate_alerts(issue, np.array([11.0]), truth, threshold=10.0, horizon_h=24, scored_from=idx[0])
    assert r["alerts"] == 1
    assert r["alerts_unscorable"] == 1
    assert np.isnan(r["precision"]) or r["precision"] == 0.0


def test_buffer_quantile_and_bootstrap():
    y = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    pred = np.zeros(5)
    assert buffer_quantile(y, pred, 0.9) == pytest.approx(7.6)
    lo, hi = bootstrap_proportion_ci([1, 0, 1, 1], n_boot=200)
    assert 0 <= lo <= hi <= 1
