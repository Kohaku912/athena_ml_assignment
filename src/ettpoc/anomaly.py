"""Exploratory residual-based cooling-fault detection study.

Signal: 6 h-ahead Ridge(T) forecast residual (actual - forecast), smoothed by a
rolling mean. Two causal threshold rules are compared on the second half of the
evaluation year (2018-01..2018-06):
  - fixed q99 on a 6 h rolling mean (calibrated on 2017-07..2017-12)
  - causal trailing 30-day q99.8 on a 24 h rolling mean (past-only, shifted 1 h)
The 24 h window matches the sustained 12 h ramp + 36 h hold fault signature and is
less sensitive to single-hour residual spikes. Synthetic faults add that profile
(3/5/8/12/20 degC) to the residual; ETT has no labelled faults, so this is a
stylised exploratory stress test, not a validated detector.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

FAULT_SIZES = (3.0, 5.0, 8.0, 12.0, 20.0)
RAMP_H, HOLD_H = 12, 36
N_EVENTS = 20
ADAPT_WIN_H = 24 * 30
ADAPT_WINDOW_H = 24
ADAPT_Q = 0.998
FIXED_WINDOW_H = 6
FIXED_Q = 0.99


def _alarm_episodes(flags: pd.Series, merge_gap: int = 6) -> int:
    times = flags.index[flags.to_numpy()]
    episodes = 0
    last = None
    for t in times:
        if last is None or (t - last) > pd.Timedelta(hours=merge_gap):
            episodes += 1
        last = t
    return episodes


def _evaluate_rule(
    roll: pd.Series,
    thr: pd.Series,
    name: str,
    window_h: int,
    split: pd.Timestamp,
    onset_candidates: pd.DatetimeIndex,
) -> list[dict]:
    ev = (roll.index >= split) & roll.notna() & thr.notna()
    clean_flags = (roll > thr) & ev
    months = (roll.index[ev].max() - roll.index[ev].min()) / pd.Timedelta(days=30.44)
    clean_fa = _alarm_episodes(clean_flags) / months if months > 0 else np.nan
    rng = np.random.default_rng(C.SEED)
    rows = []
    base = roll.fillna(0.0)
    for delta in FAULT_SIZES:
        onsets = pd.DatetimeIndex(rng.choice(onset_candidates, size=min(N_EVENTS, len(onset_candidates)), replace=False))
        hits, delays = 0, []
        for onset in onsets:
            fault = pd.Series(0.0, index=roll.index)
            rel = (roll.index - onset) / pd.Timedelta(hours=1)
            w = (rel >= 0) & (rel < RAMP_H + HOLD_H)
            fault.loc[w] = delta * np.minimum(1.0, rel[w] / RAMP_H)
            rf = (base + fault).rolling(window_h, min_periods=max(3, window_h // 2)).mean()
            win = rf[(rf.index >= onset) & (rf.index < onset + pd.Timedelta(hours=RAMP_H + HOLD_H))]
            th = thr.reindex(win.index)
            flagged = win[win > th]
            if len(flagged):
                hits += 1
                delays.append((flagged.index[0] - onset) / pd.Timedelta(hours=1))
        rows.append(
            {
                "rule": name,
                "fault_degC": delta,
                "n_events": int(len(onsets)),
                "detection_rate": hits / max(1, len(onsets)),
                "median_delay_h": float(np.median(delays)) if delays else np.nan,
                "clean_alarms_per_month": clean_fa,
            }
        )
    return rows


def run() -> pd.DataFrame:
    preds = pd.read_csv(C.PRED_DIR / "hourly_main_predictions.csv.gz")
    preds["issue_time"] = pd.to_datetime(preds["issue_time"])
    preds["target_time"] = pd.to_datetime(preds["target_time"])
    rows = []
    split = pd.Timestamp("2018-01-01")
    for name in C.HOURLY:
        d = preds[
            (preds.station == name) & (preds.framing == "T") & (preds.model == "Ridge") & (preds.horizon_h == 6)
        ].copy()
        d = d[~d.bad_target.to_numpy()].sort_values("target_time")
        res = pd.Series((d.ot_true - d.ot_pred).to_numpy(), index=pd.DatetimeIndex(d.target_time))
        idx = pd.date_range(res.index.min(), res.index.max(), freq="h")
        res = res.reindex(idx)
        cand = res.index[(res.index >= split) & (res.index + pd.Timedelta(hours=RAMP_H + HOLD_H) <= res.index.max())]

        roll_fixed = res.rolling(FIXED_WINDOW_H, min_periods=FIXED_WINDOW_H // 2).mean()
        thr_fixed_scalar = float(roll_fixed[roll_fixed.index < split].dropna().quantile(FIXED_Q))
        thr_fixed = pd.Series(thr_fixed_scalar, index=idx)

        roll_adapt = res.rolling(ADAPT_WINDOW_H, min_periods=ADAPT_WINDOW_H // 2).mean()
        thr_adapt = roll_adapt.rolling(ADAPT_WIN_H, min_periods=24 * 7).quantile(ADAPT_Q).shift(1)

        specs = [
            (f"fixed q99 (6h mean, {thr_fixed_scalar:.2f} degC, 2017-07..12)", roll_fixed, thr_fixed, FIXED_WINDOW_H),
            (f"causal trailing 30d q99.8 (24h mean)", roll_adapt, thr_adapt, ADAPT_WINDOW_H),
        ]
        for rule_name, roll, thr, wh in specs:
            rr = _evaluate_rule(roll, thr, rule_name, wh, split, cand)
            last_thr = float(thr.dropna().iloc[-1]) if thr.notna().any() else np.nan
            for r in rr:
                r.update(
                    {
                        "station": name,
                        "signal": f"6h-ahead Ridge(T) residual, {wh}h rolling mean",
                        "threshold_last": last_thr,
                    }
                )
            rows.extend(rr)
    out = pd.DataFrame(rows)
    out = out[
        [
            "station", "rule", "signal", "fault_degC", "n_events", "detection_rate",
            "median_delay_h", "clean_alarms_per_month", "threshold_last",
        ]
    ]
    out.to_csv(C.TAB_DIR / "results_anomaly.csv", index=False)
    print(f"[anomaly] rows={len(out)}")
    print(out.round(3).to_string(index=False))
    return out


if __name__ == "__main__":
    run()
