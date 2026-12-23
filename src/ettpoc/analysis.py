"""Post-experiment analyses: feature-group ablation and illustrative capacity conversion.

- Feature-group ablation: leave-one-group-out Ridge on the development validation
  window (no evaluation-year data), for hourly stations, horizons 6/24 and B/T.
- Capacity conversion: an illustrative IEC 60076-7-style steady-state scaling from
  safety-buffer degrees C to allowable load factor (explicitly assumed theta_limit
  and oil exponent; not a validated thermal model).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .data import bad_targets_known_at, clean_ot_causal, load_dataset, quality_flags, valid_at
from .evaluation import label_cutoff
from .features import build_dataset
from .models import make_ridge

BENCHMARKS = ("Persistence", "SeasonalNaive", "MovingAvg24")


def feature_group(col: str, framing: str) -> str:
    cal_prefixes = ("tod", "doy", "weekend")
    if col.startswith(cal_prefixes):
        return "Calendar"
    if col.startswith("ot_"):
        return "OT history"
    if col.endswith("_T") or col.startswith("s2_plan") or col.startswith("s2_ewm") and col.endswith("_T") or col.endswith("_change"):
        if framing in ("T", "P"):
            return "Load at T / plan" if framing == "T" else "Planned profile (t,T]"
    return "Past loads"


def feature_ablation() -> pd.DataFrame:
    """Leave-one-group-out Ridge validation MAE on development data only."""
    hp = json.loads((C.TAB_DIR / "chosen_hyperparameters.json").read_text())
    rows = []
    for name in C.HOURLY:
        spm = C.DATASETS[name]["spm"]
        df = load_dataset(name)
        flags = quality_flags(df, spm)
        ot_clean = clean_ot_causal(df[C.TARGET])
        for h_h in C.MAIN_HORIZONS:
            h_steps = C.horizon_steps(h_h, spm)
            delta = C.step_delta(name, h_steps)
            for fr in ("B", "T"):
                X, y, meta = build_dataset(df, ot_clean, flags, spm, fr, h_steps)
                tt = meta.target_time
                train_end = label_cutoff(C.TUNE_VAL_START, delta)
                val_end = label_cutoff(C.EVAL_START, delta)
                ok_train = valid_at(bad_targets_known_at(df, train_end, spm), tt)
                ok_val = valid_at(bad_targets_known_at(df, val_end, spm), tt)
                ok_input = ~meta.input_flagged.to_numpy()
                tr = ok_input & ok_train & (tt <= train_end).to_numpy()
                va = ok_input & ok_val & ((tt >= C.TUNE_VAL_START) & (tt <= val_end)).to_numpy()
                alpha = hp[name][fr][str(h_h)]["Ridge"]["alpha"]
                groups = {c: feature_group(c, fr) for c in X.columns}
                group_names = sorted(set(groups.values()))
                m_full = make_ridge(alpha).fit(X[tr], y[tr])
                mae_full = float(np.mean(np.abs(m_full.predict(X[va]) - y[va])))
                for g in group_names:
                    drop = [c for c, gg in groups.items() if gg == g]
                    keep = [c for c in X.columns if c not in drop]
                    if not keep:
                        continue
                    m = make_ridge(alpha).fit(X.loc[tr, keep], y[tr])
                    mae_without = float(np.mean(np.abs(m.predict(X.loc[va, keep]) - y[va])))
                    rows.append(
                        {
                            "station": name,
                            "horizon_h": h_h,
                            "framing": fr,
                            "removed_group": g,
                            "n_features_removed": len(drop),
                            "val_MAE_full": mae_full,
                            "val_MAE_without": mae_without,
                            "delta_MAE": mae_without - mae_full,
                            "n_val": int(va.sum()),
                        }
                    )
    return pd.DataFrame(rows)


def allowed_load_factor(buffer_deg_c: float, theta_limit_k: float, oil_exponent_x: float) -> float:
    """Steady-state relative allowable load: ((theta_limit - buffer) / theta_limit) ** (1/(2x)).

    This is an illustrative scaling only. Standard ONAN top-oil rise is approximated
    by theta_rise ~ S^(2x) with x ~ 0.8 (IEC 60076-7 oil exponent). The assumed rated
    top-oil rise theta_limit_k must be supplied; ambient temperature is absent from ETT.
    """
    if theta_limit_k <= 0:
        return float("nan")
    frac = 1.0 - buffer_deg_c / theta_limit_k
    if frac <= 0:
        return 0.0
    return float(frac ** (1.0 / (2.0 * oil_exponent_x)))


def bootstrap_primary_ci(n_boot: int = 2000) -> pd.DataFrame:
    """Day-block bootstrap 95% CI for the primary Ridge(T) skill vs persistence.

    Daily absolute-error blocks preserve within-day dependence; days are resampled
    with replacement (seed fixed). The point estimate in results_overall is pooled
    over scored rows; the CI is a percentile interval over resampled days.
    """
    preds = pd.read_csv(C.PRED_DIR / "hourly_main_predictions.csv.gz")
    preds["issue_time"] = pd.to_datetime(preds["issue_time"])
    preds["target_time"] = pd.to_datetime(preds["target_time"])
    rng = np.random.default_rng(C.SEED)
    rows = []
    for name in C.HOURLY:
        for h in C.MAIN_HORIZONS:
            m = preds[(preds.station == name) & (preds.horizon_h == h) & (preds.framing == "T") & (preds.model == "Ridge")][["issue_time", "target_time", "ot_true", "ot_pred", "bad_target"]].copy()
            p = preds[(preds.station == name) & (preds.horizon_h == h) & (preds.framing == "-") & (preds.model == "Persistence")][["issue_time", "ot_pred"]].rename(columns={"ot_pred": "pers_pred"})
            j = m.merge(p, on="issue_time", how="inner")
            j = j[~j.bad_target.to_numpy()].copy()
            j["date"] = j.target_time.dt.normalize()
            j["ae_m"] = (j.ot_pred - j.ot_true).abs()
            j["ae_p"] = (j.pers_pred - j.ot_true).abs()
            day = j.groupby("date").agg(sum_m=("ae_m", "sum"), sum_p=("ae_p", "sum"), n=("ae_m", "size")).reset_index()
            vals = np.empty(n_boot)
            idx = rng.integers(0, len(day), size=(n_boot, len(day)))
            sm = day.sum_m.to_numpy()[idx].sum(axis=1)
            sp = day.sum_p.to_numpy()[idx].sum(axis=1)
            vals = 1.0 - sm / sp
            rows.append(
                {
                    "station": name,
                    "horizon_h": h,
                    "model": "Ridge",
                    "framing": "T",
                    "n_days": int(len(day)),
                    "ci_low": float(np.quantile(vals, 0.025)),
                    "ci_high": float(np.quantile(vals, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def capacity_table() -> pd.DataFrame:
    """Illustrative capacity uplift implied by q90 safety buffers (T framing)."""
    val = pd.read_csv(C.TAB_DIR / "results_value.csv")
    extra_path = C.TAB_DIR / "results_value_extra.csv"
    if extra_path.exists():
        val = pd.concat([val, pd.read_csv(extra_path)], ignore_index=True)
    overall = pd.read_csv(C.TAB_DIR / "results_overall.csv")
    rows = []
    for st in C.HOURLY:
        for h_h in C.MAIN_HORIZONS:
            # strongest simple baseline on MAE (same scored rows) for this station/horizon
            g = overall[
                (overall.station == st) & (overall.freq == "h") & (overall.horizon_h == h_h)
                & (overall.framing == "-") & (overall.model.isin(BENCHMARKS))
            ]
            best_simple = g.sort_values("MAE").iloc[0]["model"] if len(g) else "Persistence"
            models = ("Ridge", "GBM", "LightGBM", "DLinear", "NLinear", "EnsembleV2", best_simple, "Persistence")
            for model in dict.fromkeys(models):
                fr = "T" if model in ("Ridge", "GBM") else "-"
                vr = val[
                    (val.station == st) & (val.horizon_h == h_h) & (val.framing == fr) & (val.model == model)
                ]
                if not len(vr):
                    continue
                vr = vr.iloc[0]
                vp = val[(val.station == st) & (val.horizon_h == h_h) & (val.framing == "-") & (val.model == "Persistence")].iloc[0]
                vs = val[(val.station == st) & (val.horizon_h == h_h) & (val.framing == "-") & (val.model == best_simple)].iloc[0]
                for theta_limit in (30.0, 40.0, 50.0):
                    x = 0.8
                    lf = allowed_load_factor(float(vr.buffer90_model), theta_limit, x)
                    lf_p = allowed_load_factor(float(vp.buffer90_model), theta_limit, x)
                    lf_s = allowed_load_factor(float(vs.buffer90_model), theta_limit, x)
                    rows.append(
                        {
                            "station": st,
                            "horizon_h": h_h,
                            "framing": fr,
                            "model": model,
                            "best_simple_model": best_simple,
                            "buffer90": float(vr.buffer90_model),
                            "theta_limit_K": theta_limit,
                            "oil_exponent_x": x,
                            "load_factor": lf,
                            "load_factor_persistence": lf_p,
                            "load_factor_best_simple": lf_s,
                            "uplift_vs_persistence_pct": 100.0 * (lf / lf_p - 1.0) if lf_p > 0 else float("nan"),
                            "uplift_vs_best_simple_pct": 100.0 * (lf / lf_s - 1.0) if lf_s > 0 else float("nan"),
                        }
                    )
    return pd.DataFrame(rows)


def run() -> None:
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    imp = feature_ablation()
    imp.to_csv(C.TAB_DIR / "results_importance.csv", index=False)
    ci = bootstrap_primary_ci()
    ci.to_csv(C.TAB_DIR / "results_primary_ci.csv", index=False)
    cap = capacity_table()
    cap.to_csv(C.TAB_DIR / "results_capacity.csv", index=False)
    print(f"[analysis] importance rows={len(imp)}, primary CI rows={len(ci)}, capacity rows={len(cap)}")
    print(ci.round(4).to_string(index=False))
    print(imp[imp.removed_group.notna()].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
