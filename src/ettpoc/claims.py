"""Canonical numeric claims derived from output tables.

All report/README headline numbers are computed here so that prose and tables cannot
silently drift apart. The confirmatory family is fixed a priori:

- primary model: Ridge (selected in advance; Ridge wins most development-validation
  combinations and is the simplest model)
- primary framing: T (the load at target time T explicitly allowed by the brief)
- primary horizons: 6 h and 24 h
- stations: ETTh1 and ETTh2 (4 primary comparisons vs persistence, Holm-corrected)

GBM, framing B, framing P, other horizons, alerts and margin sweeps are secondary or
exploratory unless stated otherwise.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .evaluation import holm

BENCHMARKS = ("Persistence", "SeasonalNaive", "MovingAvg24")
PRIMARY_MODEL = "Ridge"
SECONDARY_MODEL = "GBM"
PRIMARY_FRAMING = "T"
PRIMARY_HORIZONS = C.MAIN_HORIZONS


def find_row(overall: pd.DataFrame, station: str, h: int, framing: str, model: str, freq: str = "h"):
    g = overall[
        (overall.station == station)
        & (overall.freq == freq)
        & (overall.horizon_h == h)
        & (overall.framing == framing)
        & (overall.model == model)
    ]
    return g.iloc[0] if len(g) else None


def best_simple_baseline(overall: pd.DataFrame, station: str, h: int, freq: str = "h"):
    """Strongest of Persistence / SeasonalNaive / MovingAvg24 by pooled MAE (benchmark envelope)."""
    g = overall[
        (overall.station == station)
        & (overall.freq == freq)
        & (overall.horizon_h == h)
        & (overall.framing == "-")
        & (overall.model.isin(BENCHMARKS))
    ].sort_values("MAE")
    return g.iloc[0] if len(g) else None


def primary_table(overall: pd.DataFrame) -> pd.DataFrame:
    """Confirmatory table for Ridge(T) and secondary table for GBM(T), with both skills."""
    rows = []
    for model, family in ((PRIMARY_MODEL, "primary"), (SECONDARY_MODEL, "secondary")):
        sub = []
        for st in C.HOURLY:
            for h in PRIMARY_HORIZONS:
                r = find_row(overall, st, h, PRIMARY_FRAMING, model)
                p = find_row(overall, st, h, "-", "Persistence")
                bs = best_simple_baseline(overall, st, h)
                if r is None or p is None or bs is None:
                    continue
                sub.append(
                    {
                        "family": family,
                        "station": st,
                        "horizon_h": h,
                        "framing": PRIMARY_FRAMING,
                        "model": model,
                        "MAE": float(r["MAE"]),
                        "persistence_MAE": float(p["MAE"]),
                        "skill_vs_persistence": float(r["skill_vs_persistence"]),
                        "best_simple_model": str(bs["model"]),
                        "best_simple_MAE": float(bs["MAE"]),
                        "skill_vs_best_simple": float(1.0 - r["MAE"] / bs["MAE"]) if bs["MAE"] > 0 else np.nan,
                        "DM_p": float(r["DM_p"]),
                        "DM_p_holm_family": float("nan"),
                    }
                )
        df = pd.DataFrame(sub)
        if len(df):
            pv = df["DM_p"].to_numpy(dtype=float)
            df["DM_p_holm_family"] = holm(pv)
        rows.extend(df.to_dict("records"))
    return pd.DataFrame(rows)


def monthly_stability(monthly: pd.DataFrame, overall: pd.DataFrame, model: str = PRIMARY_MODEL) -> pd.DataFrame:
    """Monthly win/loss counts and worst month for the primary model (T framing)."""
    rows = []
    for st in C.HOURLY:
        for h in (6, 12, 24):
            for mode in ("persistence", "best_simple"):
                base_model = "Persistence" if mode == "persistence" else best_simple_baseline(overall, st, h)["model"]
                p = monthly[
                    (monthly.station == st) & (monthly.freq == "h") & (monthly.horizon_h == h)
                    & (monthly.model == base_model) & (monthly.framing == "-")
                ].set_index("fold")["MAE"]
                q = monthly[
                    (monthly.station == st) & (monthly.freq == "h") & (monthly.horizon_h == h)
                    & (monthly.framing == PRIMARY_FRAMING) & (monthly.model == model)
                ].set_index("fold")["MAE"]
                j = pd.DataFrame({"base": p, "model": q}).dropna()
                if not len(j):
                    continue
                j["diff_pct"] = 100.0 * (1.0 - j["model"] / j["base"])
                rows.append(
                    {
                        "station": st,
                        "horizon_h": h,
                        "model": model,
                        "baseline": base_model,
                        "baseline_mode": mode,
                        "months": int(len(j)),
                        "wins": int((j["model"] < j["base"]).sum()),
                        "median_skill_pct": float(j["diff_pct"].median()),
                        "worst_month": str(j["diff_pct"].idxmin()),
                        "worst_diff_pct": float(j["diff_pct"].min()),
                        "best_diff_pct": float(j["diff_pct"].max()),
                    }
                )
    return pd.DataFrame(rows)


def value_vs_baselines(value: pd.DataFrame, overall: pd.DataFrame) -> pd.DataFrame:
    """Safety-buffer reduction for learned models: vs persistence AND vs strongest simple baseline."""
    rows = []
    for st in C.HOURLY:
        for h in PRIMARY_HORIZONS:
            bs = best_simple_baseline(overall, st, h)
            bs_name = bs["model"] if bs is not None else "Persistence"
            vp = value[
                (value.station == st) & (value.horizon_h == h) & (value.framing == "-") & (value.model == "Persistence")
            ].iloc[0]
            vs = value[
                (value.station == st) & (value.horizon_h == h) & (value.framing == "-") & (value.model == bs_name)
            ].iloc[0]
            for model in (PRIMARY_MODEL, SECONDARY_MODEL):
                vm = value[
                    (value.station == st) & (value.horizon_h == h) & (value.framing == "T") & (value.model == model)
                ].iloc[0]
                rows.append(
                    {
                        "station": st,
                        "horizon_h": h,
                        "model": model,
                        "framing": "T",
                        "buffer90_model": float(vm.buffer90_model),
                        "buffer90_persistence": float(vp.buffer90_model),
                        "reduction_vs_persistence": float(vp.buffer90_model - vm.buffer90_model),
                        "best_simple_model": bs_name,
                        "buffer90_best_simple": float(vs.buffer90_model),
                        "reduction_vs_best_simple": float(vs.buffer90_model - vm.buffer90_model),
                    }
                )
    return pd.DataFrame(rows)


def key_claims(t: dict) -> dict:
    """Compact dictionary of every number that slides/README quote as a claim."""
    overall, monthly, value = t["overall"], t["monthly"], t["value"]
    pt = primary_table(overall)
    ci_path = C.TAB_DIR / "results_primary_ci.csv"
    if ci_path.exists():
        ci = pd.read_csv(ci_path)
        pt["skill_ci_low"] = np.nan
        pt["skill_ci_high"] = np.nan
        for i, r in pt.iterrows():
            g = ci[(ci.station == r["station"]) & (ci.horizon_h == r["horizon_h"]) & (ci.model == "Ridge")]
            if len(g) and r["family"] == "primary":
                pt.loc[i, "skill_ci_low"] = float(g.iloc[0]["ci_low"])
                pt.loc[i, "skill_ci_high"] = float(g.iloc[0]["ci_high"])
    vt = value_vs_baselines(value, overall)
    ms = monthly_stability(monthly, overall)
    alerts = t["alerts"]
    alert_rows = []
    hot_station = max(
        C.HOURLY,
        key=lambda s: int(
            alerts[(alerts.station == s) & (alerts.model == "CurrentOT")]["episodes"].iloc[0]
        ) if len(alerts[(alerts.station == s) & (alerts.model == "CurrentOT")]) else 0,
    )
    for h in PRIMARY_HORIZONS:
        for model in (PRIMARY_MODEL, SECONDARY_MODEL):
            a = alerts[
                (alerts.station == hot_station) & (alerts.horizon_h == h) & (alerts.framing == "T")
                & (alerts.model == model) & (alerts.margin == 0)
            ]
            if not len(a):
                continue
            a = a.iloc[0]
            alert_rows.append(
                {
                    "station": hot_station,
                    "horizon_h": h,
                    "model": model,
                    "framing": "T",
                    "margin": 0.0,
                    "episodes": int(a["episodes"]),
                    "useful_lead_h": min(C.ALERT_USEFUL_LEAD_H, max(1, h // 2)),
                    "recall_early": float(a["recall_early"]),
                    "recall_early_ci_lo": float(a["recall_early_ci_lo"]),
                    "recall_early_ci_hi": float(a["recall_early_ci_hi"]),
                    "recall_useful": float(a["recall_useful"]),
                    "recall_useful_ci_lo": float(a["recall_useful_ci_lo"]),
                    "recall_useful_ci_hi": float(a["recall_useful_ci_hi"]),
                    "median_lead_h": float(a["median_lead_h"]),
                    "precision": float(a["precision"]),
                    "false_alarms_per_month": float(a["false_alarms_per_month"]),
                }
            )
    # sensitivity: fallback share, non-fallback skill, all-rows skill for primary rows
    sens = []
    for st in C.HOURLY:
        for h in PRIMARY_HORIZONS:
            for model in (PRIMARY_MODEL, SECONDARY_MODEL):
                r = find_row(overall, st, h, PRIMARY_FRAMING, model)
                if r is None:
                    continue
                sens.append(
                    {
                        "station": st,
                        "horizon_h": h,
                        "model": model,
                        "fallback_share": float(r["fallback_share"]),
                        "skill_vs_persistence": float(r["skill_vs_persistence"]),
                        "skill_excl_fallback": float(r["skill_excl_fallback"]) if pd.notna(r["skill_excl_fallback"]) else None,
                        "skill_all_rows": float(r["skill_all_rows"]) if pd.notna(r["skill_all_rows"]) else None,
                    }
                )
    # illustrative capacity for Ridge(T) and GBM(T) at theta_limit 30/50 K
    cap = t.get("capacity")
    cap_rows = []
    if cap is not None and len(cap):
        sub = cap[(cap.framing == "T") & (cap.model.isin([PRIMARY_MODEL, SECONDARY_MODEL, "LightGBM", "DLinear", "NLinear", "EnsembleV2"]))]
        for _, r in sub.iterrows():
            cap_rows.append(
                {
                    "station": str(r["station"]),
                    "horizon_h": int(r["horizon_h"]),
                    "model": str(r["model"]),
                    "theta_limit_K": float(r["theta_limit_K"]),
                    "oil_exponent_x": float(r["oil_exponent_x"]),
                    "buffer90": float(r["buffer90"]),
                    "load_factor": float(r["load_factor"]),
                    "uplift_vs_persistence_pct": float(r["uplift_vs_persistence_pct"]),
                    "uplift_vs_best_simple_pct": float(r["uplift_vs_best_simple_pct"]),
                    "best_simple_model": str(r["best_simple_model"]),
                }
            )
    ext = t.get("extended")
    extra = t.get("extra")
    adv = t.get("advanced")
    alerts_extra = t.get("alerts_extra")
    prob = t.get("prob_alerts")
    cost = t.get("cost_alerts")
    value_extra = t.get("value_extra")
    anom = t.get("anomaly")
    ext_rows = ext.to_dict("records") if ext is not None and len(ext) else []
    extra_rows = extra.to_dict("records") if extra is not None and len(extra) else []
    anom_rows = anom.to_dict("records") if anom is not None and len(anom) else []
    out = {
        "definitions": {
            "primary_model": PRIMARY_MODEL,
            "secondary_model": SECONDARY_MODEL,
            "primary_framing": PRIMARY_FRAMING,
            "primary_horizons": list(PRIMARY_HORIZONS),
            "alert_primary_margin": 0.0,
            "useful_lead_rule": "min(12, H/2) hours",
            "capacity_assumption": "theta_rise ~ S^(2*0.8), rated top-oil rise theta_limit assumed (not measured)",
            "extended_status": "exploratory; framing T only, horizons 6/24, hourly stations; anomaly detection synthetic-fault study",
        },
        "primary_and_secondary": pt.to_dict("records"),
        "alerts_margin0": alert_rows,
        "value": vt.to_dict("records"),
        "monthly_stability": ms.to_dict("records"),
        "sensitivity": sens,
        "capacity": cap_rows,
        "extended_models": ext_rows,
        "extra_models": extra_rows,
        "advanced_models": adv.to_dict("records") if adv is not None and len(adv) else [],
        "alerts_extra_margin0": alerts_extra.to_dict("records") if alerts_extra is not None and len(alerts_extra) else [],
        "prob_alerts": prob.to_dict("records") if prob is not None and len(prob) else [],
        "cost_alerts": cost.to_dict("records") if cost is not None and len(cost) else [],
        "value_extra": value_extra.to_dict("records") if value_extra is not None and len(value_extra) else [],
        "anomaly": anom_rows,
    }
    return out


def write_key_claims(t: dict, path) -> dict:
    claims = key_claims(t)
    # make plain-python JSON-safe
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o
    claims = clean(claims)
    path.write_text(json.dumps(claims, indent=2, ensure_ascii=False), encoding="utf-8")
    return claims
