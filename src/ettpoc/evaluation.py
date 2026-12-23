"""Metrics, rolling-origin folds, significance tests, alert scoring and value simulation.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def point_metrics(y, yhat) -> dict:
    """MAE, RMSE, bias (forecast minus truth) and sample size."""
    e = np.asarray(yhat, dtype=float) - np.asarray(y, dtype=float)
    return {
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e**2))),
        "Bias": float(np.mean(e)),
        "n": int(len(e)),
    }


def diebold_mariano(e_model, e_bench, h: int = 1) -> tuple[float, float]:
    """DM test on absolute-error loss differentials with HAC variance (h-1 lags).

    Negative statistic means the model is better. Returns (stat, two-sided p).
    """
    if h < 1:
        raise ValueError("horizon h must be >= 1")
    d = np.abs(np.asarray(e_model, dtype=float)) - np.abs(np.asarray(e_bench, dtype=float))
    d = d[~np.isnan(d)]
    n = len(d)
    if n <= 2 * h:
        raise ValueError(f"need more than 2h = {2 * h} loss differentials, got {n}")
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[: n - k]) / n for k in range(h)]
    var = gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))
    if not var > 0:
        return (0.0, 1.0) if d.mean() == 0 else (float(np.sign(d.mean()) * np.inf), 0.0)
    stat = d.mean() / np.sqrt(var / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjustment of a family of p-values (NaN entries are left as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def monthly_folds(start: pd.Timestamp = C.EVAL_START, end: pd.Timestamp = C.EVAL_END):
    """(start, end) of monthly test windows, defined by target time."""
    for s in pd.date_range(start, end - pd.Timedelta(days=1), freq="MS"):
        yield s, min(s + pd.offsets.MonthBegin(1), end)


def label_cutoff(test_start: pd.Timestamp, horizon_delta: pd.Timedelta) -> pd.Timestamp:
    """Refit time of a test window whose targets start at `test_start`."""
    return pd.Timestamp(test_start) - horizon_delta


def fold_masks(target_time: pd.Series, start: pd.Timestamp, end: pd.Timestamp, horizon_delta: pd.Timedelta):
    """(labels available at refit time, test rows with targets in [start, end))."""
    cutoff = label_cutoff(start, horizon_delta)
    return target_time <= cutoff, (target_time >= start) & (target_time < end)


def bootstrap_proportion_ci(flags, n_boot: int = 1000, seed: int = C.SEED) -> tuple[float, float]:
    """95% bootstrap CI for a proportion (returns (nan, nan) when empty)."""
    a = np.asarray(flags, dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def buffer_quantile(y_true, y_pred, q: float = 0.90) -> float:
    """One-sided safety buffer: empirical q-quantile of (actual - forecast) error."""
    e = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.quantile(e, q))


# ---------------------------------------------------------------------------
# Alert simulation
# ---------------------------------------------------------------------------

def exceedance_episodes(ot: pd.Series, threshold: float, merge_gap_h: int = C.ALERT_MERGE_GAP_H, spm: int = 1):
    """Contiguous periods above threshold; runs closer than merge_gap_h hours are merged."""
    above = ot > threshold
    times = ot.index[above.to_numpy()]
    gap = pd.Timedelta(hours=merge_gap_h)
    episodes: list[list[pd.Timestamp]] = []
    for t in times:
        if episodes and (t - episodes[-1][1]) <= gap:
            episodes[-1][1] = t
        else:
            episodes.append([t, t])
    return [(s, e) for s, e in episodes]


def evaluate_alerts(
    issue_times,
    predicted_ot_T,
    ot_true_series: pd.Series,
    threshold: float,
    horizon_h: int = 24,
    tolerance_h: int = C.ALERT_TOLERANCE_H,
    merge_gap_h: int = C.ALERT_MERGE_GAP_H,
    scored_from: pd.Timestamp | None = None,
    useful_lead_h: int | None = None,
) -> dict:
    """Episode-level alert evaluation for hourly data.

    A useful advance warning is at least `useful_lead_h` hours before onset; by
    default min(12, horizon//2) so a 6 h forecast is judged against 3 h, not against
    an impossible 12 h lead.
    """
    issue_times = pd.DatetimeIndex(issue_times)
    if useful_lead_h is None:
        useful_lead_h = min(C.ALERT_USEFUL_LEAD_H, max(1, int(horizon_h) // 2))
    alerts = issue_times[np.asarray(predicted_ot_T, dtype=float) > threshold]
    observed = ot_true_series.notna()
    above = ot_true_series > threshold
    H = pd.Timedelta(hours=horizon_h)
    hour = pd.Timedelta(hours=1)

    def fully_observed(lo, hi) -> bool:
        window = observed[lo:hi]
        return len(window) == round((hi - lo) / hour) + 1 and bool(window.all())

    episodes, unscorable_episodes = [], 0
    for onset, end in exceedance_episodes(ot_true_series, threshold, merge_gap_h=merge_gap_h):
        if scored_from is not None and onset < scored_from:
            continue
        if fully_observed(onset - merge_gap_h * hour, onset - hour):
            episodes.append((onset, end))
        else:
            unscorable_episodes += 1

    leads, episode_hit, useful_hit = [], [], []
    for onset, _ in episodes:
        in_window = alerts[(alerts >= onset - H) & (alerts <= onset - hour)]
        if len(in_window):
            lead = (onset - in_window.min()) / hour
            leads.append(lead)
            episode_hit.append(1.0)
            useful_hit.append(1.0 if lead >= useful_lead_h else 0.0)
        else:
            episode_hit.append(0.0)
            useful_hit.append(0.0)
    recall_ci = bootstrap_proportion_ci(useful_hit)
    early_ci = bootstrap_proportion_ci(episode_hit)

    true_alerts = false_alerts = 0
    hot_times = above[above].index
    outcome = []
    tol = pd.Timedelta(hours=tolerance_h)
    for t in alerts:
        target = t + H
        lo, hi = target - tol, target + tol
        if len(hot_times) and ((hot_times >= lo) & (hot_times <= hi)).any():
            true_alerts += 1
            outcome.append("true")
        elif fully_observed(lo, hi):
            false_alerts += 1
            outcome.append("false")
        else:
            outcome.append("unscorable")
    alarm_id = np.cumsum(np.r_[True, np.diff(alerts) != hour]) if len(alerts) else np.array([])
    if len(alerts):
        alarms = pd.Series(outcome, dtype=object).groupby(alarm_id)
        false_alarms = int(alarms.apply(lambda o: (o == "false").all()).sum())
        n_alarms = int(alarms.ngroups)
    else:
        false_alarms, n_alarms = 0, 0
    months = (issue_times.max() - issue_times.min()) / pd.Timedelta(days=30.44) if len(issue_times) else np.nan
    scored = true_alerts + false_alerts
    recall_useful = float(np.mean(useful_hit)) if episodes else float("nan")
    return {
        "episodes": len(episodes),
        "episodes_unscorable": unscorable_episodes,
        "recall_early": float(np.mean(episode_hit)) if episodes else float("nan"),
        "recall_early_ci_lo": early_ci[0],
        "recall_early_ci_hi": early_ci[1],
        "recall_useful": recall_useful,
        "recall_useful_ci_lo": recall_ci[0],
        "recall_useful_ci_hi": recall_ci[1],
        "median_lead_h": float(np.median(leads)) if leads else float("nan"),
        "alerts": int(len(alerts)),
        "alerts_unscorable": int(len(alerts) - scored),
        "precision": float(true_alerts / scored) if scored else float("nan"),
        "false_alerts_per_month": float(false_alerts) / months if np.isfinite(months) and months > 0 else float("nan"),
        "alarms": n_alarms,
        "false_alarms_per_month": float(false_alarms) / months if np.isfinite(months) and months > 0 else float("nan"),
    }


def alert_threshold_from_dev(df: pd.DataFrame, bad: pd.Series, spm: int) -> float:
    """Proxy alarm threshold: q95 of valid development-period OT (before the eval year)."""
    first = pd.Timestamp(C.EVAL_START)
    dev = df.loc[df.index <= first, C.TARGET]
    bad_dev = bad.reindex(dev.index).fillna(False)
    return float(dev[~bad_dev].quantile(C.ALERT_QUANTILE))
