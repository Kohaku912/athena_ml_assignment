"""Episode-level alert evaluation tables (shared by experiment and CLI).
"""

from __future__ import annotations

import pandas as pd

from . import config as C
from .data import load_dataset, quality_flags
from .evaluation import evaluate_alerts

BENCHMARKS = ("Persistence", "SeasonalNaive", "MovingAvg24")
TRADEOFF_BENCHMARKS = ("Persistence", "MovingAvg24")


def alert_tables_for_station(name: str, df: pd.DataFrame, ps: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Build primary alert rows (margin 0) and exploratory margin trade-off rows.

    Primary rule: fixed at margin 0 (no post-hoc margin selection). Margin sweeps
    are written only as exploratory trade-off curves.
    """
    spm = C.DATASETS[name]["spm"]
    if spm != 1:
        raise ValueError("alert evaluation is defined for hourly datasets only")
    flags = quality_flags(df, 1)
    dev_end = C.EVAL_START - pd.Timedelta(days=1)
    dev_ot = df.loc[df.index <= dev_end, C.TARGET]
    dev_bad = flags.bad_target.reindex(dev_ot.index).fillna(False)
    alert_thr = float(dev_ot[~dev_bad].quantile(C.ALERT_QUANTILE))
    truth_start = C.EVAL_START - pd.Timedelta(hours=48)
    truth = df[C.TARGET].where(~flags.bad_target)[truth_start:C.EVAL_END]

    alert_rows: list[dict] = []
    trade_rows: list[dict] = []
    for h_h in C.MAIN_HORIZONS:
        ph = ps[ps.horizon_h == h_h]
        frames: dict[tuple[str, str], pd.DataFrame] = {}
        for m in BENCHMARKS:
            d = ph[(ph.framing == "-") & (ph.model == m)]
            if len(d):
                frames[("-", m)] = d.sort_values("issue_time")
        for fr in ("B", "T", "P"):
            for m in ("Ridge", "GBM"):
                d = ph[(ph.framing == fr) & (ph.model == m)]
                if len(d):
                    frames[(fr, m)] = d.sort_values("issue_time")
        # Status quo: threshold alarm on current OT (no advance warning by construction).
        r0 = evaluate_alerts([], [], truth, alert_thr, horizon_h=h_h, scored_from=C.EVAL_START)
        r0.update({"recall_early": 0.0, "median_lead_h": 0.0})
        alert_rows.append(
            {
                "station": name,
                "horizon_h": h_h,
                "system": "Threshold alarm on current OT (status quo)",
                "framing": "-",
                "model": "CurrentOT",
                "margin": 0.0,
                "threshold": alert_thr,
                **r0,
            }
        )
        for (fr, m), d in sorted(frames.items()):
            d = d[~d.bad_target.to_numpy()]
            pred = d.ot_pred.to_numpy()
            r = evaluate_alerts(d.issue_time, pred, truth, alert_thr, horizon_h=h_h, scored_from=C.EVAL_START)
            alert_rows.append(
                {
                    "station": name,
                    "horizon_h": h_h,
                    "system": f"{h_h}h forecast alarm: {m} ({fr})",
                    "framing": fr,
                    "model": m,
                    "margin": 0.0,
                    "threshold": alert_thr,
                    **r,
                }
            )
            # Exploratory trade-off over margins (never used for a primary claim).
            if m in ("Ridge", "GBM") or m == "Persistence":
                for margin in C.ALERT_MARGINS:
                    rm = evaluate_alerts(
                        d.issue_time, pred + margin, truth, alert_thr, horizon_h=h_h, scored_from=C.EVAL_START
                    )
                    trade_rows.append(
                        {
                            "station": name,
                            "horizon_h": h_h,
                            "rule": "forecast + margin",
                            "framing": fr,
                            "model": m,
                            "margin": margin,
                            "threshold": alert_thr,
                            **rm,
                        }
                    )
            if m == "Persistence":
                for margin in C.ALERT_MARGINS:
                    rm = evaluate_alerts(
                        d.issue_time, d.ot_now.to_numpy() + margin, truth, alert_thr, horizon_h=h_h, scored_from=C.EVAL_START
                    )
                    trade_rows.append(
                        {
                            "station": name,
                            "horizon_h": h_h,
                            "rule": "current OT / persistence + margin",
                            "framing": "-",
                            "model": "CurrentOT_or_Persistence",
                            "margin": margin,
                            "threshold": alert_thr,
                            **rm,
                        }
                    )
    return alert_rows, trade_rows


def build_alert_tables(preds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute all alert tables from hourly main-horizon predictions."""
    alert_rows: list[dict] = []
    trade_rows: list[dict] = []
    for name in C.HOURLY:
        ps = preds[preds.station == name]
        if not len(ps):
            continue
        df = load_dataset(name)
        a, tr = alert_tables_for_station(name, df, ps)
        alert_rows.extend(a)
        trade_rows.extend(tr)
    return pd.DataFrame(alert_rows), pd.DataFrame(trade_rows)


def run() -> None:
    """CLI: recompute alert tables from saved predictions (same code as experiment)."""
    pred_path = C.PRED_DIR / "hourly_main_predictions.csv.gz"
    preds = pd.read_csv(pred_path)
    alerts, trade = build_alert_tables(preds)
    alerts.to_csv(C.TAB_DIR / "results_alerts.csv", index=False)
    trade.to_csv(C.TAB_DIR / "results_alert_tradeoff.csv", index=False)
    print("[alerts] rows:", len(alerts), "tradeoff rows:", len(trade))


if __name__ == "__main__":
    run()
