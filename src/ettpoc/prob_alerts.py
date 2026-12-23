"""Probability-based alert rules from quantile forecasts (exploratory).

For the primary setting (hourly ETTh1/ETTh2, framing T, 6h/24h), fit gradient-
boosted quantile models for delta-OT at levels 0.80/0.90/0.95 on each fold's
training rows (excluding the last 60 days for conformal calibration), then raise
an alert when the predicted upper OT bound exceeds the proxy alarm threshold.
Both raw quantile and split-conformal-adjusted upper bounds are evaluated with
the same episode-level alert metrics as the main report. Exploratory only.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config as C
from .data import bad_targets_known_at, clean_ot_causal, load_dataset, quality_flags, valid_at
from .evaluation import evaluate_alerts, fold_masks, label_cutoff, monthly_folds
from .features import build_dataset
from .models import conformal_quantile, make_gbm

QUANTILES = (0.80, 0.90, 0.95)
CAL_DAYS = 60


def run() -> None:
    t0 = time.time()
    hp = json.loads((C.TAB_DIR / "chosen_hyperparameters.json").read_text())
    rows = []
    for name in C.HOURLY:
        df = load_dataset(name)
        flags = quality_flags(df, 1)
        ot_clean = clean_ot_causal(df[C.TARGET])
        dev_end = C.EVAL_START - pd.Timedelta(days=1)
        dev_ot = df.loc[df.index <= dev_end, C.TARGET]
        dev_bad = flags.bad_target.reindex(dev_ot.index).fillna(False)
        alert_thr = float(dev_ot[~dev_bad].quantile(C.ALERT_QUANTILE))
        truth = df[C.TARGET].where(~flags.bad_target)[C.EVAL_START - pd.Timedelta(hours=48):C.EVAL_END]
        for h in C.MAIN_HORIZONS:
            delta_td = C.step_delta(name, h)
            X, y, meta = build_dataset(df, ot_clean, flags, 1, "T", h)
            params = hp[name]["T"][str(h)]["GBM"]
            params = {**params, "max_iter": 120}
            frames = {q: [] for q in QUANTILES}
            for start, end in monthly_folds():
                cutoff = label_cutoff(start, delta_td)
                bad_known = bad_targets_known_at(df, cutoff, 1)
                available, test = fold_masks(meta.target_time, start, end, delta_td)
                label_ok = valid_at(bad_known, meta.target_time)
                usable = available.to_numpy() & label_ok & (~meta.input_flagged.to_numpy())
                test_mask = test.to_numpy()
                if test_mask.sum() == 0 or usable.sum() < 200:
                    continue
                cal_start = cutoff - pd.Timedelta(days=CAL_DAYS)
                tt = meta.target_time
                train_q = usable & (tt <= cal_start).to_numpy()
                cal = usable & (tt > cal_start).to_numpy()
                X_test = X[test_mask]
                m_test = meta[test_mask]
                ot_now = m_test.ot_now.to_numpy()
                fb = m_test.input_flagged.to_numpy()
                for q in QUANTILES:
                    # Raw upper bound uses every label available at the fold cutoff.
                    raw_model = make_gbm(params, quantile=q).fit(X[usable], y[usable])
                    raw = raw_model.predict(X_test)
                    # Conformalised upper bound holds out the last 60 days for calibration.
                    if train_q.sum() > 0 and cal.sum() >= 50:
                        cal_model = make_gbm(params, quantile=q).fit(X[train_q], y[train_q])
                        score = y[cal].to_numpy() - cal_model.predict(X[cal])
                        adj = conformal_quantile(np.maximum(score, 0.0), 1.0 - q)
                    else:
                        adj = 0.0
                    ot_raw = np.where(fb, ot_now, ot_now + raw)
                    ot_conf = np.where(fb, ot_now, ot_now + raw + adj)
                    fold_label = start.strftime("%Y-%m")
                    for kind, pred in (("raw", ot_raw), ("conformal", ot_conf)):
                        frames[q].append(
                            pd.DataFrame(
                                {
                                    "q": q,
                                    "kind": kind,
                                    "fold": fold_label,
                                    "issue_time": m_test.index,
                                    "pred": pred,
                                }
                            )
                        )
                print(f"  [prob_alerts] {name} H={h}h {start:%Y-%m}", flush=True)
            for q in QUANTILES:
                if not frames[q]:
                    continue
                allf = pd.concat(frames[q], ignore_index=True)
                for kind in ("raw", "conformal"):
                    d = allf[allf.kind == kind].sort_values("issue_time")
                    r = evaluate_alerts(pd.DatetimeIndex(d.issue_time), d.pred.to_numpy(), truth, alert_thr, horizon_h=h, scored_from=C.EVAL_START)
                    rows.append(
                        {
                            "station": name,
                            "horizon_h": h,
                            "framing": "T",
                            "model": f"GBM-q{int(100*q)}",
                            "upper_kind": kind,
                            "margin": 0.0,
                            "threshold": alert_thr,
                            **r,
                        }
                    )
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "results_prob_alerts.csv", index=False)
    print(f"[prob_alerts] rows={len(out)}, elapsed={time.time()-t0:.1f}s")
    cols = ["station", "horizon_h", "model", "upper_kind", "episodes", "recall_early", "recall_early_ci_lo", "recall_early_ci_hi", "median_lead_h", "recall_useful", "precision", "false_alarms_per_month"]
    print(out[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
