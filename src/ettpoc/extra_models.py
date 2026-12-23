"""Additional literature-inspired models: DLinear(T), NLinear(T), LightGBM(T), EnsembleV2.

All are evaluated on the primary setting (hourly ETTh1/ETTh2, framing T, 6h/24h,
12 monthly rolling-origin folds, same causal training cutoff, quality exclusions
and persistence fallback). Exploratory, separate from the confirmatory Ridge(T) tests.
"""

from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .data import bad_targets_known_at, clean_ot_causal, load_dataset, quality_flags, valid_at
from .evaluation import buffer_quantile, diebold_mariano, evaluate_alerts, fold_masks, label_cutoff, monthly_folds
from .experiment import tuning_split
from .features import build_dataset
from .models import make_ridge

LOOKBACK = 168  # 7 days of hourly OT history
KERNEL = 25  # moving-average kernel from the DLinear paper
BENCHMARKS = ("Persistence", "SeasonalNaive", "MovingAvg24")
DL_ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0)
LGB_GRID = [
    {"objective": "regression_l1", "num_leaves": 7, "learning_rate": 0.03, "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l1", "num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l1", "num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l1", "num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l2", "num_leaves": 7, "learning_rate": 0.03, "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l2", "num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l2", "num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l2", "num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8},
    {"objective": "regression_l1", "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 20, "feature_fraction": 0.7, "bagging_fraction": 0.8},
    {"objective": "regression_l2", "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 20, "feature_fraction": 0.7, "bagging_fraction": 0.8},
    {"objective": "regression_l1", "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 100, "feature_fraction": 0.7, "bagging_fraction": 0.8},
    {"objective": "regression_l2", "num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 100, "feature_fraction": 0.7, "bagging_fraction": 0.8},
    {"objective": "huber", "alpha": 1.0, "num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8},
]


def _window_matrix(ot: pd.Series, positions: np.ndarray, lookback: int) -> np.ndarray:
    arr = ot.to_numpy(dtype=float)
    idx = positions[:, None] - (lookback - 1) + np.arange(lookback)[None, :]
    if idx.min() < 0:
        raise ValueError("not enough history for the requested window")
    return arr[idx]


def _moving_average_edge(win: np.ndarray, kernel: int) -> np.ndarray:
    pad = (kernel - 1) // 2
    padded = np.pad(win, ((0, 0), (pad, pad)), mode="edge")
    cs = np.cumsum(np.concatenate([np.zeros((len(win), 1)), padded], axis=1), axis=1)
    return (cs[:, kernel:] - cs[:, :-kernel]) / kernel


def build_linear_features(df: pd.DataFrame, ot_clean: pd.Series, X: pd.DataFrame):
    """DLinear(T) and NLinear(T) feature matrices and static column names."""
    pos = df.index.get_indexer(X.index)
    win = _window_matrix(ot_clean, pos, LOOKBACK)
    trend = _moving_average_edge(win, KERNEL)
    seasonal = win - trend
    last = win[:, -1:]
    cal_cols = [c for c in X.columns if c.startswith(("tod", "doy", "weekend"))]
    static_cols = cal_cols + [c + "_T" for c in C.LOAD_COLS] + ["s2_T"]
    static = X[static_cols].to_numpy(dtype=float)
    dlinear = np.hstack([trend, seasonal, static])
    nlinear = np.hstack([win - last, static])
    return dlinear, nlinear, static_cols


def _lgb_params(params: dict) -> dict:
    p = dict(params)
    p.setdefault("feature_fraction", 0.8)
    p.setdefault("bagging_fraction", 0.8)
    p.update(
        {
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbose": -1,
            "seed": C.SEED,
            "force_col_wise": True,
        }
    )
    return p


def tune_lightgbm(X, y, meta, df, delta):
    tr, va = tuning_split(df, meta, delta, 1)
    best = None
    for params in LGB_GRID:
        dtrain = lgb.Dataset(X[tr], label=y[tr])
        dval = lgb.Dataset(X[va], label=y[va], reference=dtrain)
        model = lgb.train(
            _lgb_params(params),
            dtrain,
            num_boost_round=2000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        pred = model.predict(X[va], num_iteration=model.best_iteration)
        mae = float(np.mean(np.abs(pred - y[va])))
        cand = {"params": params, "best_iteration": int(model.best_iteration), "val_MAE": mae, "n_train": int(tr.sum())}
        if best is None or mae < best["val_MAE"]:
            best = cand
    return best


def tune_linear_alpha(feat_dl, feat_nl, y, tr, va):
    out = {}
    for name, feat in (("DLinear", feat_dl), ("NLinear", feat_nl)):
        best_alpha, best_mae = None, np.inf
        for alpha in DL_ALPHAS:
            m = make_ridge(alpha).fit(feat[tr], y[tr])
            mae = float(np.mean(np.abs(m.predict(feat[va]) - y[va])))
            if mae < best_mae:
                best_mae, best_alpha = mae, alpha
        out[name] = {"alpha": best_alpha, "val_MAE": best_mae}
    return out


def _pooled_metrics(err, pers, ot_true, ot_pred, fb, h, best_simple_mae, best_simple_name):
    mae = float(np.mean(np.abs(err)))
    try:
        dm_stat, dm_p = diebold_mariano(err, pers, h=h)
    except ValueError:
        dm_stat = dm_p = np.nan
    nonfb = ~fb
    return {
        "MAE": mae,
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "Bias": float(np.mean(err)),
        "n_scored": int(len(err)),
        "skill_vs_persistence": 1 - mae / float(np.mean(np.abs(pers))),
        "skill_vs_best_simple": 1 - mae / best_simple_mae if best_simple_mae > 0 else np.nan,
        "best_simple_model": best_simple_name,
        "DM_stat": dm_stat,
        "DM_p": dm_p,
        "fallback_share": float(fb.mean()),
        "skill_excl_fallback": 1 - float(np.mean(np.abs(err[nonfb]))) / float(np.mean(np.abs(pers[nonfb]))) if nonfb.any() else np.nan,
    }


def run() -> None:
    t0 = time.time()
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    overall = pd.read_csv(C.TAB_DIR / "results_overall.csv")
    main_pred = pd.read_csv(C.PRED_DIR / "hourly_main_predictions.csv.gz")
    main_pred["issue_time"] = pd.to_datetime(main_pred["issue_time"])
    ext_pred_path = C.PRED_DIR / "hourly_extended_predictions.csv.gz"
    ext_pred = pd.read_csv(ext_pred_path) if ext_pred_path.exists() else pd.DataFrame()
    if len(ext_pred):
        ext_pred["issue_time"] = pd.to_datetime(ext_pred["issue_time"])

    rows: list[dict] = []
    monthly_rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []
    hp: dict = {}

    for name in C.HOURLY:
        df = load_dataset(name)
        flags = quality_flags(df, 1)
        ot_clean = clean_ot_causal(df[C.TARGET])
        for h in C.MAIN_HORIZONS:
            delta = C.step_delta(name, h)
            X, y, meta = build_dataset(df, ot_clean, flags, 1, "T", h)
            feat_dl, feat_nl, _ = build_linear_features(df, ot_clean, X)
            tr_tune, va_tune = tuning_split(df, meta, delta, 1)
            lin = tune_linear_alpha(feat_dl, feat_nl, y.to_numpy(), tr_tune, va_tune)
            lgb_tune = tune_lightgbm(X, y, meta, df, delta)
            hp[f"{name}_{h}"] = {"DLinear": lin["DLinear"], "NLinear": lin["NLinear"], "LightGBM": lgb_tune}
            print(f"[extra] {name} H={h}: tuned (DL alpha={lin['DLinear']['alpha']}, NL alpha={lin['NLinear']['alpha']}, LGB {lgb_tune['params']['objective']} it={lgb_tune['best_iteration']})", flush=True)

            gbase = overall[(overall.station == name) & (overall.freq == "h") & (overall.horizon_h == h) & (overall.framing == "-") & (overall.model.isin(BENCHMARKS))].sort_values("MAE")
            best_simple_name = str(gbase.iloc[0]["model"]) if len(gbase) else "Persistence"
            best_simple_mae = float(gbase.iloc[0]["MAE"]) if len(gbase) else np.nan
            models = ("DLinear", "NLinear", "LightGBM")
            store = {m: {"err": [], "pers": [], "ot_true": [], "ot_pred": [], "fb": []} for m in models}
            for start, end in monthly_folds():
                fold_label = start.strftime("%Y-%m")
                cutoff = label_cutoff(start, delta)
                bad_known = bad_targets_known_at(df, cutoff, 1)
                available, test = fold_masks(meta.target_time, start, end, delta)
                label_ok = valid_at(bad_known, meta.target_time)
                train_mask = available.to_numpy() & label_ok & (~meta.input_flagged.to_numpy())
                test_mask = test.to_numpy()
                if test_mask.sum() == 0 or train_mask.sum() < 200:
                    continue
                y_test = y.to_numpy()[test_mask]
                m_test = meta[test_mask]
                scored = ~m_test.bad_target.to_numpy()
                ot_true = m_test.ot_true.to_numpy()
                ot_now = m_test.ot_now.to_numpy()
                fb = m_test.input_flagged.to_numpy()
                e_pers = (ot_now - ot_true)[scored]
                ytr = y.to_numpy()
                preds = {}
                for name_m, feat, alpha in (
                    ("DLinear", feat_dl, lin["DLinear"]["alpha"]),
                    ("NLinear", feat_nl, lin["NLinear"]["alpha"]),
                ):
                    mdl = make_ridge(alpha).fit(feat[train_mask], ytr[train_mask])
                    preds[name_m] = np.where(fb, 0.0, mdl.predict(feat[test_mask]))
                rounds = max(50, int(round(lgb_tune["best_iteration"] * train_mask.sum() / max(1, lgb_tune["n_train"]))))
                dtrain = lgb.Dataset(X[train_mask], label=ytr[train_mask])
                lgb_model = lgb.train(_lgb_params(lgb_tune["params"]), dtrain, num_boost_round=rounds)
                preds["LightGBM"] = np.where(fb, 0.0, lgb_model.predict(X[test_mask]))
                for m in models:
                    delta_pred = preds[m]
                    ot_pred = ot_now + delta_pred
                    e = (ot_pred - ot_true)[scored]
                    store[m]["err"].append(e)
                    store[m]["pers"].append(e_pers)
                    store[m]["ot_true"].append(ot_true[scored])
                    store[m]["ot_pred"].append(ot_pred[scored])
                    store[m]["fb"].append(fb[scored])
                    monthly_rows.append({"station": name, "horizon_h": h, "framing": "T", "model": m, "fold": fold_label, "MAE": float(np.mean(np.abs(e))), "n_scored": int(scored.sum())})
                    pred_frames.append(
                        pd.DataFrame(
                            {
                                "station": name, "horizon_h": h, "framing": "T", "model": m, "fold": fold_label,
                                "issue_time": m_test.index, "target_time": m_test.target_time.to_numpy(),
                                "ot_now": ot_now, "ot_true": ot_true, "ot_pred": ot_pred,
                                "bad_target": m_test.bad_target.to_numpy(), "input_flagged": fb,
                            }
                        )
                    )
            for m in models:
                st = store[m]
                if not st["err"]:
                    continue
                err = np.concatenate(st["err"]); pers = np.concatenate(st["pers"])
                ot_true = np.concatenate(st["ot_true"]); ot_pred = np.concatenate(st["ot_pred"]); fb = np.concatenate(st["fb"])
                met = _pooled_metrics(err, pers, ot_true, ot_pred, fb, h, best_simple_mae, best_simple_name)
                rows.append({"station": name, "freq": "h", "horizon_h": h, "framing": "T", "model": m, **met})

    extra = pd.DataFrame(rows)
    extra_monthly = pd.DataFrame(monthly_rows)
    extra_preds = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    extra_preds.to_csv(C.PRED_DIR / "hourly_extra_predictions.csv.gz", index=False, compression="gzip")
    (C.TAB_DIR / "tuning_extra.json").write_text(json.dumps(hp, indent=2, default=str))

    # ---- EnsembleV2: equal-weight average of all available models (exploratory) ----
    # Base keys from main predictions; require all models to be aligned on issue_time.
    ens_rows = []
    ens_monthly = []
    ens_frames = []
    if len(ext_pred) and len(extra_preds):
        for name in C.HOURLY:
            for h in C.MAIN_HORIZONS:
                base = main_pred[
                    (main_pred.station == name) & (main_pred.horizon_h == h) & (main_pred.framing == "T") & (main_pred.model == "Ridge")
                ].copy()
                if not len(base):
                    continue
                base = base[["station", "horizon_h", "framing", "fold", "issue_time", "target_time", "ot_now", "ot_true", "bad_target", "input_flagged"]].copy()
                base["ot_pred"] = np.nan
                # collect delta predictions from each model
                parts = []
                for src, model_filter in (
                    (main_pred, ["Ridge", "GBM"]),
                    (ext_pred, ["MLP", "LSTM", "Transformer", "GreyBox"]),
                    (extra_preds, ["DLinear", "NLinear", "LightGBM"]),
                ):
                    d = src[(src.station == name) & (src.horizon_h == h) & (src.framing == "T") & (src.model.isin(model_filter))]
                    d = d[["fold", "issue_time", "model", "ot_pred", "ot_now"]].copy()
                    d["delta"] = d["ot_pred"] - d["ot_now"]
                    d = d.drop_duplicates(subset=["model", "issue_time"])
                    parts.append(d)
                allp = pd.concat(parts, ignore_index=True)
                pivot = allp.pivot_table(index=["fold", "issue_time"], columns="model", values="delta").reset_index()
                base = base.merge(pivot, on=["fold", "issue_time"], how="left")
                model_cols = [c for c in ["Ridge", "GBM", "MLP", "LSTM", "Transformer", "GreyBox", "DLinear", "NLinear", "LightGBM"] if c in base.columns]
                base["delta_mean"] = base[model_cols].mean(axis=1)
                base["ot_pred"] = base["ot_now"] + base["delta_mean"]
                base["ot_pred"] = np.where(base["input_flagged"].to_numpy(), base["ot_now"].to_numpy(), base["ot_pred"].to_numpy())
                base["model"] = "EnsembleV2"
                # pool
                scored = ~base["bad_target"].to_numpy()
                err_all = (base["ot_pred"] - base["ot_true"]).to_numpy()
                pers_all = (base["ot_now"] - base["ot_true"]).to_numpy()
                fb_all = base["input_flagged"].to_numpy()
                gbase = overall[(overall.station == name) & (overall.freq == "h") & (overall.horizon_h == h) & (overall.framing == "-") & (overall.model.isin(BENCHMARKS))].sort_values("MAE")
                bs_name = str(gbase.iloc[0]["model"]); bs_mae = float(gbase.iloc[0]["MAE"])
                met = _pooled_metrics(err_all[scored], pers_all[scored], base["ot_true"].to_numpy()[scored], base["ot_pred"].to_numpy()[scored], fb_all[scored], h, bs_mae, bs_name)
                ens_rows.append({"station": name, "freq": "h", "horizon_h": h, "framing": "T", "model": "EnsembleV2", **met})
                for fold_label, g in base.groupby("fold"):
                    sc = ~g["bad_target"].to_numpy()
                    ens_monthly.append({"station": name, "horizon_h": h, "framing": "T", "model": "EnsembleV2", "fold": fold_label, "MAE": float(np.mean(np.abs((g["ot_pred"] - g["ot_true"]).to_numpy()[sc]))) if sc.any() else np.nan, "n_scored": int(sc.sum())})
                    ens_frames.append(g)
    if ens_rows:
        extra = pd.concat([extra, pd.DataFrame(ens_rows)], ignore_index=True)
        extra_monthly = pd.concat([extra_monthly, pd.DataFrame(ens_monthly)], ignore_index=True)
        if ens_frames:
            pd.concat(ens_frames, ignore_index=True).to_csv(C.PRED_DIR / "hourly_ensemble_v2_predictions.csv.gz", index=False, compression="gzip")

    extra.to_csv(C.TAB_DIR / "results_extra.csv", index=False)
    extra_monthly.to_csv(C.TAB_DIR / "results_extra_monthly.csv", index=False)

    # ---- safety buffers and alerts for the extra models (exploratory) ----
    import pandas as _pd
    other = _pd.concat([main_pred[main_pred.framing == "T"], ext_pred[ext_pred.framing == "T"]], ignore_index=True) if len(ext_pred) else main_pred[main_pred.framing == "T"]
    base_other = overall[(overall.freq == "h") & (overall.framing == "-") & (overall.model.isin(BENCHMARKS))]
    all_extra_pred = _pd.concat([extra_preds, _pd.concat(ens_frames, ignore_index=True) if ens_frames else _pd.DataFrame()], ignore_index=True) if len(extra_preds) else _pd.DataFrame()
    value_rows = []
    alert_extra_rows = []
    if len(all_extra_pred):
        for name in C.HOURLY:
            df = load_dataset(name)
            flags = quality_flags(df, 1)
            dev_end = C.EVAL_START - _pd.Timedelta(days=1)
            dev_ot = df.loc[df.index <= dev_end, C.TARGET]
            dev_bad = flags.bad_target.reindex(dev_ot.index).fillna(False)
            alert_thr = float(dev_ot[~dev_bad].quantile(C.ALERT_QUANTILE))
            truth = df[C.TARGET].where(~flags.bad_target)[C.EVAL_START - _pd.Timedelta(hours=48):C.EVAL_END]
            for h in C.MAIN_HORIZONS:
                gbest = base_other[(base_other.station == name) & (base_other.horizon_h == h)].sort_values("MAE")
                best_simple = str(gbest.iloc[0]["model"])
                best_mae = float(gbest.iloc[0]["MAE"])
                for m in ("DLinear", "NLinear", "LightGBM", "EnsembleV2"):
                    d = all_extra_pred[(all_extra_pred.station == name) & (all_extra_pred.horizon_h == h) & (all_extra_pred.model == m)]
                    if not len(d):
                        continue
                    sc = ~d.bad_target.to_numpy()
                    dsc = d[sc]
                    yt = dsc.ot_true.to_numpy(); yp = dsc.ot_pred.to_numpy()
                    # persistence baseline predictions on same rows
                    pbase = main_pred[(main_pred.station == name) & (main_pred.horizon_h == h) & (main_pred.framing == "-") & (main_pred.model == "Persistence")].set_index("issue_time")
                    p_ot = pbase["ot_pred"].reindex(_pd.DatetimeIndex(dsc.issue_time)).to_numpy()
                    buf_m = buffer_quantile(yt, yp, 0.90)
                    buf_p = buffer_quantile(yt, p_ot, 0.90)
                    bsimple = main_pred[(main_pred.station == name) & (main_pred.horizon_h == h) & (main_pred.framing == "-") & (main_pred.model == best_simple)].set_index("issue_time")["ot_pred"].reindex(_pd.DatetimeIndex(dsc.issue_time)).to_numpy()
                    buf_s = buffer_quantile(yt, bsimple, 0.90)
                    value_rows.append({
                        "station": name, "freq": "h", "horizon_h": h, "framing": "T", "model": m, "n": len(yt),
                        "buffer90_persistence": buf_p, "buffer90_model": buf_m, "reduction90": buf_p - buf_m,
                        "buffer95_persistence": buffer_quantile(yt, p_ot, 0.95), "buffer95_model": buffer_quantile(yt, yp, 0.95), "reduction95": buffer_quantile(yt, p_ot, 0.95) - buffer_quantile(yt, yp, 0.95),
                        "best_simple_model": best_simple, "buffer90_best_simple": buf_s, "reduction_vs_best_simple": buf_s - buf_m,
                    })
                    dd = d[~d.bad_target.to_numpy()]
                    r = evaluate_alerts(_pd.DatetimeIndex(dd.issue_time), dd.ot_pred.to_numpy(), truth, alert_thr, horizon_h=h, scored_from=C.EVAL_START)
                    alert_extra_rows.append({"station": name, "horizon_h": h, "framing": "T", "model": m, "margin": 0.0, "threshold": alert_thr, **r})
        _pd.DataFrame(value_rows).to_csv(C.TAB_DIR / "results_value_extra.csv", index=False)
        _pd.DataFrame(alert_extra_rows).to_csv(C.TAB_DIR / "results_alerts_extra.csv", index=False)
    print(f"[extra] rows={len(extra)}, elapsed={time.time()-t0:.1f}s")
    print(extra.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
