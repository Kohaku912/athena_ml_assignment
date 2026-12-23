"""Development-selected cost-aware 24h alert rule (exploratory).

A q90 upper bound on delta-OT is shifted by an offset selected only on the
4-month development validation window (2017-03-01..2017-06-30) so that
  cost = ratio * missed hot episodes + false alarms
is minimised for an assumed false-alarm/miss cost ratio. The frozen offsets
are then evaluated on the 12-month test year. No test-year threshold tuning.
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
from .models import make_gbm

COST_RATIOS = (2, 5, 10, 20)
OFFSETS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)


def _q90_predict(X, y, meta, df, name, h, params, start, end, cutoff):
    available, test = fold_masks(meta.target_time, start, end, C.step_delta(name, h))
    label_ok = valid_at(bad_targets_known_at(df, cutoff, 1), meta.target_time)
    usable = available.to_numpy() & label_ok & (~meta.input_flagged.to_numpy())
    test_mask = test.to_numpy()
    if test_mask.sum() == 0 or usable.sum() < 200:
        return None
    model = make_gbm(params, quantile=0.90).fit(X[usable], y[usable])
    raw = model.predict(X[test_mask])
    m = meta[test_mask]
    ot_now = m.ot_now.to_numpy()
    pred = np.where(m.input_flagged.to_numpy(), ot_now, ot_now + raw)
    return m.index, pred


def _dev_metrics(issue_times, pred, truth_dev, threshold):
    return evaluate_alerts(
        pd.DatetimeIndex(issue_times),
        pred,
        truth_dev,
        threshold,
        horizon_h=24,
        scored_from=C.TUNE_VAL_START,
    )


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
        h = 24
        X, y, meta = build_dataset(df, ot_clean, flags, 1, "T", h)
        params = {**hp[name]["T"][str(h)]["GBM"], "max_iter": 120}
        cutoff_val = label_cutoff(C.TUNE_VAL_START, C.step_delta(name, h))
        bad_known_val = bad_targets_known_at(df, cutoff_val, 1)
        label_ok = valid_at(bad_known_val, meta.target_time)
        train_mask = (
            (meta.target_time <= cutoff_val).to_numpy()
            & label_ok
            & (~meta.input_flagged.to_numpy())
        )
        val_mask = (
            ((meta.target_time >= C.TUNE_VAL_START) & (meta.target_time < C.EVAL_START)).to_numpy()
            & (~meta.input_flagged.to_numpy())
        )
        model = make_gbm(params, quantile=0.90).fit(X[train_mask], y[train_mask])
        raw_val = model.predict(X[val_mask])
        m_val = meta[val_mask]
        pred_val = m_val.ot_now.to_numpy() + raw_val
        truth = df[C.TARGET].where(~flags.bad_target)
        truth_dev = truth[(truth.index >= C.TUNE_VAL_START) & (truth.index < C.EVAL_START)]
        dev_eval = {}
        for off in OFFSETS:
            r = _dev_metrics(m_val.index, pred_val + off, truth_dev, alert_thr)
            dev_eval[off] = r
        # test 12 monthly folds (one q90 raw model per fold)
        issue_all, pred_all = [], []
        for start, end in monthly_folds():
            cutoff = label_cutoff(start, C.step_delta(name, h))
            out = _q90_predict(X, y, meta, df, name, h, params, start, end, cutoff)
            if out is None:
                continue
            issue_all.append(out[0])
            pred_all.append(out[1])
        if issue_all:
            issue_t = pd.DatetimeIndex(np.concatenate([x.to_numpy() for x in issue_all]))
            pred_t = np.concatenate(pred_all)
        else:
            issue_t = pd.DatetimeIndex([])
            pred_t = np.array([])
        truth_eval = truth[C.EVAL_START - pd.Timedelta(hours=48) : C.EVAL_END]
        for ratio in (None, *COST_RATIOS):
            if ratio is None:
                off = 0.0
                dev = dev_eval[off]
                rule = "offset 0 (reference)"
            else:
                def cost(off):
                    d = dev_eval[off]
                    ep = d["episodes"] or 0
                    miss = ep * (1 - d["recall_early"])
                    months = (m_val.index.max() - m_val.index.min()) / pd.Timedelta(days=30.44)
                    fa = d["false_alarms_per_month"] * months
                    return ratio * miss + fa

                off = min(OFFSETS, key=lambda o: (cost(o), -dev_eval[o]["recall_early"], abs(o)))
                dev = dev_eval[off]
                rule = f"dev cost ratio {ratio}"
            test = evaluate_alerts(
                issue_t,
                pred_t + off,
                truth_eval,
                alert_thr,
                horizon_h=h,
                scored_from=C.EVAL_START,
            )
            rows.append(
                {
                    "station": name,
                    "horizon_h": h,
                    "framing": "T",
                    "model": "GBM-q90 raw",
                    "rule": rule,
                    "cost_ratio": ratio if ratio is not None else 0,
                    "offset_degC": off,
                    "dev_episodes": dev["episodes"],
                    "dev_recall_early": dev["recall_early"],
                    "dev_false_alarms_per_month": dev["false_alarms_per_month"],
                    "dev_cost_per_month": (
                        None
                        if ratio is None
                        else ratio * (dev["episodes"] or 0) * (1 - dev["recall_early"]) / 4.0
                        + dev["false_alarms_per_month"]
                    ),
                    **test,
                }
            )
            print(
                f"[cost_alerts] {name} H={h} ratio={ratio} offset={off:+.1f} "
                f"dev_early={dev['recall_early']} test_early={test['recall_early']:.3f} "
                f"test_useful={test['recall_useful']:.3f} fa={test['false_alarms_per_month']:.2f}",
                flush=True,
            )
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "results_cost_alerts.csv", index=False)
    print(f"[cost_alerts] rows={len(out)}, elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    run()
