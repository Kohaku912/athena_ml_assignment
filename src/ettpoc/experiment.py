"""Main experiment: tuning on development data, then 12-fold rolling-origin evaluation.

Every model is refit at the first issue time of each monthly fold using only labels
observed by then. Framing B = strict, T = load at T allowed by the brief,
P = planned load profile over (t, T] (extension).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from . import config as C
from .alerts import build_alert_tables
from .data import (
    bad_targets_known_at,
    clean_ot_causal,
    load_dataset,
    quality_flags,
    valid_at,
)
from .evaluation import (
    bootstrap_proportion_ci,
    buffer_quantile,
    diebold_mariano,
    evaluate_alerts,
    fold_masks,
    holm,
    label_cutoff,
    monthly_folds,
    point_metrics,
)
from .features import build_dataset
from .models import fit_predict_cqr, make_gbm, make_ridge

RIDGE_ALPHAS = [1, 10, 100, 300, 1000, 3000, 10000, 30000, 100000]
GBM_GRID = [
    {"learning_rate": 0.05, "max_leaf_nodes": 15, "min_samples_leaf": 50},
    {"learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 50},
    {"learning_rate": 0.03, "max_leaf_nodes": 31, "min_samples_leaf": 100},
]
BENCHMARKS = ("Persistence", "SeasonalNaive", "MovingAvg24")


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def tuning_split(df: pd.DataFrame, meta: pd.DataFrame, horizon_delta: pd.Timedelta, spm: int):
    """(train_mask, val_mask) in development data only."""
    tt = meta.target_time
    train_end = label_cutoff(C.TUNE_VAL_START, horizon_delta)
    val_end = label_cutoff(C.EVAL_START, horizon_delta)
    ok_train = valid_at(bad_targets_known_at(df, train_end, spm), tt)
    ok_val = valid_at(bad_targets_known_at(df, val_end, spm), tt)
    ok_input = ~meta.input_flagged.to_numpy()
    tr = ok_input & ok_train & (tt <= train_end).to_numpy()
    va = ok_input & ok_val & ((tt >= C.TUNE_VAL_START) & (tt <= val_end)).to_numpy()
    return tr, va


def tune_models(X, y, meta, df, horizon_delta, spm, tune_gbm: bool):
    """Select Ridge alpha (and GBM params for hourly data) on development validation MAE."""
    tr, va = tuning_split(df, meta, horizon_delta, spm)
    rows = []
    best = {}
    for alpha in RIDGE_ALPHAS:
        m = make_ridge(alpha).fit(X[tr], y[tr])
        rows.append({"model": "Ridge", "params": {"alpha": alpha}, "val_MAE": mae(m.predict(X[va]), y[va])})
    r_best = min(rows, key=lambda r: r["val_MAE"])
    best["Ridge"] = r_best["params"]
    if tune_gbm:
        gbm_rows = []
        for params in GBM_GRID:
            m = make_gbm(params).fit(X[tr], y[tr])
            gbm_rows.append({"model": "GBM", "params": params, "val_MAE": mae(m.predict(X[va]), y[va])})
        g_best = min(gbm_rows, key=lambda r: r["val_MAE"])
        best["GBM"] = g_best["params"]
        rows += gbm_rows
    return best, rows


def _predictions_frame(base: pd.DataFrame, delta: np.ndarray, model: str, framing: str) -> pd.DataFrame:
    out = base.copy()
    out["model"] = model
    out["framing"] = framing
    out["ot_pred"] = out["ot_now"].to_numpy() + delta
    return out


def run() -> None:
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict] = []
    monthly_rows: list[dict] = []
    tuning_rows: list[dict] = []
    hyperparams: dict = {}
    # keyed by (station, H_hours, framing, model) -> list of test DataFrames
    preds_main: dict[tuple, list[pd.DataFrame]] = defaultdict(list)
    # keyed by (station, H_hours, model) -> list of baseline test DataFrames (framing '-')
    preds_base: dict[tuple, list[pd.DataFrame]] = defaultdict(list)
    alert_rows: list[dict] = []
    trade_rows: list[dict] = []
    interval_rows: list[dict] = []
    resolution_rows: list[dict] = []
    noise_rows: list[dict] = []
    value_rows: list[dict] = []

    for name in C.ALL_DATA:
        spec = C.DATASETS[name]
        spm, kind = spec["spm"], spec["kind"]
        df = load_dataset(name)
        flags = quality_flags(df, spm)
        ot_clean = clean_ot_causal(df[C.TARGET])
        # Development period hot threshold (valid OT only, up to eval start - 1 day).
        dev_end = C.EVAL_START - pd.Timedelta(days=1)
        dev_ot = df.loc[df.index <= dev_end, C.TARGET]
        dev_bad = flags.bad_target.reindex(dev_ot.index).fillna(False)
        hot_thr = float(dev_ot[~dev_bad].quantile(C.ALERT_QUANTILE))
        alert_thr = float(dev_ot[~dev_bad].quantile(C.ALERT_QUANTILE))

        horizons_h = C.HORIZONS_HOURLY if kind == "hourly" else C.HORIZONS_15MIN
        combos: list[tuple[int, str, bool]] = []
        for h_h in horizons_h:
            combos.append((h_h, "B", False))
            combos.append((h_h, "T", False))
            if kind == "hourly" and h_h in C.MAIN_HORIZONS:
                combos.append((h_h, "P", False))
        # switch third tuple element -> tune GBM for hourly
        combos = [(h, fr, kind == "hourly") for h, fr, _ in combos]

        print(f"[{name}] start ({len(combos)} combos)", flush=True)
        combos_by_h = defaultdict(list)
        for h_h, fr, tg in combos:
            combos_by_h[(h_h, tg)].append(fr)

        for (h_h, tune_gbm), framings in combos_by_h.items():
            h_steps = C.horizon_steps(h_h, spm)
            delta = C.step_delta(name, h_steps)
            for fr in framings:
                X, y, meta = build_dataset(df, ot_clean, flags, spm, fr, h_steps)
                params, trows = tune_models(X, y, meta, df, delta, spm, tune_gbm)
                for r in trows:
                    tuning_rows.append(
                        {
                            "station": name,
                            "freq": spec["freq"],
                            "horizon_h": h_h,
                            "framing": fr,
                            **{k: v for k, v in r.items() if k != "params"},
                            "params": json.dumps(r["params"]),
                        }
                    )
                hyperparams.setdefault(name, {}).setdefault(fr, {})[str(h_h)] = params

                # Store per-model error vectors for pooled DM/MAE later.
                err_store: dict[str, dict[str, list[np.ndarray]]] = defaultdict(
                    lambda: {
                        "y": [], "pred": [], "persist": [], "fallback": [], "ot_true": [], "ot_pred": [],
                        "minute0": [], "all_err": [], "all_pers": [],
                    }
                )
                store_preds = kind == "hourly" and h_h in C.MAIN_HORIZONS

                for start, end in monthly_folds():
                    cutoff = label_cutoff(start, delta)
                    bad_known = bad_targets_known_at(df, cutoff, spm)
                    available, test = fold_masks(meta.target_time, start, end, delta)
                    label_ok = valid_at(bad_known, meta.target_time)
                    testmask = test.to_numpy()
                    usable = available.to_numpy() & label_ok & (~meta.input_flagged.to_numpy())
                    train_mask = usable

                    if testmask.sum() == 0:
                        continue
                    X_test = X[testmask]
                    y_test = y[testmask].to_numpy()
                    m_test = meta[testmask]
                    bad_target_test = m_test.bad_target.to_numpy()
                    scored = ~bad_target_test
                    n_total = len(y_test)
                    n_scored = int(scored.sum())
                    ot_true = m_test.ot_true.to_numpy()
                    ot_now = m_test.ot_now.to_numpy()
                    fallback = m_test.input_flagged.to_numpy()
                    hot_mask = scored & (ot_true > hot_thr)

                    baseline_deltas = {
                        "Persistence": np.zeros(n_total),
                        "SeasonalNaive": m_test.ot_seasonal.to_numpy() - ot_now,
                        "MovingAvg24": m_test.ot_ma24.to_numpy() - ot_now,
                    }
                    deltas: dict[str, np.ndarray] = dict(baseline_deltas)
                    if n_scored > 0:
                        ridge = make_ridge(params["Ridge"]["alpha"]).fit(X[train_mask], y[train_mask])
                        deltas["Ridge"] = np.where(fallback, 0.0, ridge.predict(X_test))
                        if "GBM" in params:
                            gbm = make_gbm(params["GBM"]).fit(X[train_mask], y[train_mask])
                            deltas["GBM"] = np.where(fallback, 0.0, gbm.predict(X_test))
                        else:
                            gbm = None
                    else:
                        ridge = gbm = None

                    # Persistence errors on scored rows for DM / skill / hot MAE.
                    e_pers = baseline_deltas["Persistence"][scored] - y_test[scored]
                    mae_pers = float(np.mean(np.abs(e_pers))) if n_scored else float("nan")

                    for model_name, delta_pred in deltas.items():
                        ot_pred = ot_now + delta_pred
                        e = (ot_pred - ot_true)[scored]
                        m = point_metrics(ot_true[scored], ot_pred[scored]) if n_scored else {"MAE": np.nan, "RMSE": np.nan, "Bias": np.nan, "n": 0}
                        is_learned = model_name in ("Ridge", "GBM")
                        dm_stat = dm_p = float("nan")
                        if is_learned and n_scored > 2 * h_h:
                            try:
                                dm_stat, dm_p = diebold_mariano(e, e_pers, h=h_h)
                            except ValueError:
                                pass
                        skill = 1 - m["MAE"] / mae_pers if n_scored and mae_pers > 0 else np.nan
                        hot_model = float(np.mean(np.abs((ot_pred - ot_true)[hot_mask]))) if hot_mask.sum() else float("nan")
                        hot_pers = float(np.mean(np.abs((ot_now - ot_true)[hot_mask]))) if hot_mask.sum() else float("nan")
                        fb_share = float(fallback[scored].mean()) if is_learned and n_scored else 0.0
                        fr_label = "-" if model_name in BENCHMARKS else fr
                        if model_name in BENCHMARKS and fr != "B":
                            # Baselines do not depend on the framing: record once (in the B loop).
                            pass
                        else:
                            monthly_rows.append(
                                {
                                    "station": name,
                                    "freq": spec["freq"],
                                    "horizon_h": h_h,
                                    "framing": fr_label,
                                    "model": model_name,
                                    "fold": start.strftime("%Y-%m"),
                                    "MAE": m["MAE"],
                                    "n_scored": n_scored,
                                }
                            )
                        st = err_store[model_name]
                        st["y"].append(y_test[scored])
                        st["pred"].append((delta_pred - y_test)[scored])
                        st["persist"].append(e_pers)
                        st["ot_true"].append(ot_true[scored])
                        st["ot_pred"].append(ot_pred[scored])
                        st["fallback"].append(fallback[scored])
                        min0 = (m_test.target_time.dt.minute.to_numpy() == 0)[scored]
                        st["minute0"].append(min0)
                        st["all_err"].append(delta_pred - y_test)
                        st["all_pers"].append(baseline_deltas["Persistence"] - y_test)

                        if store_preds:
                            base = m_test.loc[:, ["target_time", "ot_now", "ot_true", "bad_target", "input_flagged"]].copy()
                            base["issue_time"] = base.index
                            base["station"] = name
                            base["horizon_h"] = h_h
                            base["fold"] = start.strftime("%Y-%m")
                            pf = _predictions_frame(base.reset_index(drop=True), delta_pred, model_name, fr_label)
                            if is_learned:
                                preds_main[(name, h_h, fr, model_name)].append(pf)
                            elif model_name == "Persistence" or (model_name in BENCHMARKS):
                                # store baselines once per (station, horizon), only when framing B loop is active
                                if fr == "B":
                                    preds_base[(name, h_h, model_name)].append(pf)

                    # ---- CQR intervals for hourly main horizons, framings B/T ----
                    if kind == "hourly" and h_h in C.MAIN_HORIZONS and fr in ("B", "T") and "GBM" in params:
                        cal_start = cutoff - pd.Timedelta(days=C.CAL_DAYS)
                        tt = meta.target_time
                        ok_input = ~meta.input_flagged.to_numpy()
                        train_q = usable & ok_input & (tt <= cal_start).to_numpy()
                        cal = usable & ok_input & (tt > cal_start).to_numpy()
                        if train_q.sum() > 200 and cal.sum() > 50:
                            raw_lo, raw_hi, cqr_lo, cqr_hi, q = fit_predict_cqr(
                                X[train_q], y[train_q], X[cal], y[cal], X_test, params["GBM"]
                            )
                            good = scored & (~fallback)
                            if good.sum():
                                for label, lo_all, hi_all in (("raw_qr", raw_lo, raw_hi), ("cqr", cqr_lo, cqr_hi)):
                                    cover = float(np.mean((y_test[good] >= lo_all[good]) & (y_test[good] <= hi_all[good])))
                                    width = float(np.mean(hi_all[good] - lo_all[good]))
                                    interval_rows.append(
                                        {
                                            "station": name,
                                            "horizon_h": h_h,
                                            "framing": fr,
                                            "fold": start.strftime("%Y-%m"),
                                            "kind": label,
                                            "coverage": cover,
                                            "width": width,
                                            "n": int(good.sum()),
                                            "conformal_q": q,
                                        }
                                    )

                # ---- aggregate this combo ----
                summary = []
                for model_name, st in err_store.items():
                    if not st["y"]:
                        continue
                    if model_name in BENCHMARKS and fr != "B":
                        continue
                    y_all = np.concatenate(st["y"])
                    err_all = np.concatenate(st["pred"])  # delta_pred - y
                    e_pers_all = np.concatenate(st["persist"])
                    ot_true_all = np.concatenate(st["ot_true"])
                    ot_pred_all = np.concatenate(st["ot_pred"])
                    fb_all = np.concatenate(st["fallback"])
                    mae_m = float(np.mean(np.abs(err_all)))
                    mae_p = float(np.mean(np.abs(e_pers_all)))
                    is_learned = model_name in ("Ridge", "GBM")
                    dm_stat = dm_p = float("nan")
                    if is_learned and len(y_all) > 2 * h_h:
                        try:
                            dm_stat, dm_p = diebold_mariano(err_all, e_pers_all, h=h_h)
                        except ValueError:
                            pass
                    hot = ot_true_all > hot_thr
                    nonfb = ~fb_all
                    mae_nonfb = float(np.mean(np.abs(err_all[nonfb]))) if nonfb.any() else np.nan
                    mae_p_nonfb = float(np.mean(np.abs(e_pers_all[nonfb]))) if nonfb.any() else np.nan
                    skill_nonfb = 1 - mae_nonfb / mae_p_nonfb if np.isfinite(mae_p_nonfb) and mae_p_nonfb > 0 else np.nan
                    all_err = np.concatenate(st["all_err"])
                    all_pers = np.concatenate(st["all_pers"])
                    mae_all_rows = float(np.mean(np.abs(all_err)))
                    mae_p_all_rows = float(np.mean(np.abs(all_pers)))
                    skill_all_rows = 1 - mae_all_rows / mae_p_all_rows if mae_p_all_rows > 0 else np.nan
                    summary.append(
                        {
                            "station": name,
                            "freq": spec["freq"],
                            "horizon_h": h_h,
                            "framing": "-" if model_name in BENCHMARKS else fr,
                            "model": model_name,
                            "MAE": mae_m,
                            "RMSE": float(np.sqrt(np.mean(err_all**2))),
                            "Bias": float(np.mean(err_all)),
                            "n_scored": len(y_all),
                            "skill_vs_persistence": 1 - mae_m / mae_p if mae_p > 0 else np.nan,
                            "DM_stat": dm_stat,
                            "DM_p": dm_p,
                            "MAE_hot": float(np.mean(np.abs(err_all[hot]))) if hot.sum() else np.nan,
                            "MAE_hot_persistence": float(np.mean(np.abs(e_pers_all[hot]))) if hot.sum() else np.nan,
                            "n_hot": int(hot.sum()),
                            "fallback_share": float(fb_all.mean()) if is_learned and len(fb_all) else 0.0,
                            "n_fallback": int(fb_all.sum()) if is_learned else 0,
                            "MAE_excl_fallback": mae_nonfb,
                            "skill_excl_fallback": skill_nonfb,
                            "MAE_all_rows": mae_all_rows,
                            "skill_all_rows": skill_all_rows,
                            "n_all_rows": len(all_err),
                        }
                    )
                    min0 = np.concatenate(st["minute0"]) if st["minute0"] else np.zeros(len(y_all), dtype=bool)
                    if min0.any():
                        mae_m0 = float(np.mean(np.abs(err_all[min0])))
                        mae_p0 = float(np.mean(np.abs(e_pers_all[min0])))
                        resolution_rows.append(
                            {
                                "station": name,
                                "freq": spec["freq"],
                                "horizon_h": h_h,
                                "framing": "-" if model_name in BENCHMARKS else fr,
                                "model": model_name,
                                "MAE_minute0": mae_m0,
                                "MAE_persistence_minute0": mae_p0,
                                "skill_vs_persistence_minute0": 1 - mae_m0 / mae_p0 if mae_p0 > 0 else np.nan,
                                "n_minute0": int(min0.sum()),
                            }
                        )
                # Per-combo rows are pooled across folds; append them now.
                metric_rows.extend(summary)

                # ---- value buffers (hourly main horizons) ----
                if kind == "hourly" and h_h in C.MAIN_HORIZONS:
                    for model_name, st in err_store.items():
                        if not st["y"] or (model_name in BENCHMARKS and fr != "B"):
                            continue
                        y_all = np.concatenate(st["y"])
                        ot_true_all = np.concatenate(st["ot_true"])
                        ot_pred_all = np.concatenate(st["ot_pred"])
                        e_pers_all = np.concatenate(st["persist"])
                        # persistence prediction = ot_true - e_pers? store not needed: use delta 0 => ot_now = ot_pred_model? 
                        # reconstruct persistence pred from y_all: y_all = ot_true - ot_now; persistence pred ot_now = ot_true - y_all
                        pers_pred = ot_true_all - y_all
                        buf90_p = buffer_quantile(ot_true_all, pers_pred, 0.90)
                        buf95_p = buffer_quantile(ot_true_all, pers_pred, 0.95)
                        buf90_m = buffer_quantile(ot_true_all, ot_pred_all, 0.90)
                        buf95_m = buffer_quantile(ot_true_all, ot_pred_all, 0.95)
                        value_rows.append(
                            {
                                "station": name,
                                "freq": spec["freq"],
                                "horizon_h": h_h,
                                "framing": "-" if model_name in BENCHMARKS else fr,
                                "model": model_name,
                                "n": len(y_all),
                                "buffer90_persistence": buf90_p,
                                "buffer90_model": buf90_m,
                                "reduction90": buf90_p - buf90_m,
                                "buffer95_persistence": buf95_p,
                                "buffer95_model": buf95_m,
                                "reduction95": buf95_p - buf95_m,
                            }
                        )

                # ---- plan noise sensitivity (P framing, hourly main horizons) ----
                if kind == "hourly" and fr == "P" and h_h in C.MAIN_HORIZONS:
                    for srow in summary:
                        if srow["model"] in ("Ridge", "GBM"):
                            noise_rows.append(
                                {
                                    "station": name,
                                    "horizon_h": h_h,
                                    "model": srow["model"],
                                    "sigma": 0.0,
                                    "seed": 0,
                                    "MAE": srow["MAE"],
                                    "skill_vs_persistence": srow["skill_vs_persistence"],
                                }
                            )
                    noisy_sets = {}
                    for sigma in C.NOISE_SIGMAS:
                        for seed in C.NOISE_SEEDS:
                            Xn, yn, metan = build_dataset(
                                df, ot_clean, flags, spm, fr, h_steps, load_sigma=sigma, seed=seed
                            )
                            noisy_sets[(sigma, seed)] = Xn.reindex(X.index)
                    for start, end in monthly_folds():
                        cutoff = label_cutoff(start, delta)
                        bad_known = bad_targets_known_at(df, cutoff, spm)
                        available, test = fold_masks(meta.target_time, start, end, delta)
                        label_ok = valid_at(bad_known, meta.target_time)
                        usable = available.to_numpy() & label_ok & (~meta.input_flagged.to_numpy())
                        testmask = test.to_numpy()
                        if testmask.sum() == 0:
                            continue
                        bad_target_test = meta.bad_target.to_numpy()[testmask]
                        scored = ~bad_target_test
                        fallback = meta.input_flagged.to_numpy()[testmask]
                        y_test = y.to_numpy()[testmask]
                        ot_now = meta.ot_now.to_numpy()[testmask]
                        ot_true = meta.ot_true.to_numpy()[testmask]
                        e_pers = ot_now[scored] - ot_true[scored]
                        mae_pers = float(np.mean(np.abs(e_pers))) if scored.any() else np.nan
                        ridge = make_ridge(params["Ridge"]["alpha"]).fit(X[usable], y[usable])
                        gbm = make_gbm(params["GBM"]).fit(X[usable], y[usable])
                        idx_test = X.index[testmask]
                        for (sigma, seed), Xn in noisy_sets.items():
                            Xnt = Xn.loc[idx_test]
                            for mname, mdl in (("Ridge", ridge), ("GBM", gbm)):
                                pred = np.where(fallback, 0.0, mdl.predict(Xnt))
                                mae_m = float(np.mean(np.abs((pred - y_test)[scored])))
                                noise_rows.append(
                                    {
                                        "station": name,
                                        "horizon_h": h_h,
                                        "model": mname,
                                        "sigma": sigma,
                                        "seed": seed,
                                        "MAE": mae_m,
                                        "skill_vs_persistence": 1 - mae_m / mae_pers if mae_pers > 0 else np.nan,
                                    }
                                )
                print(f"  {name} H={h_h}h framing={fr}: done", flush=True)


    # ================= persist tables =================
    metric_df = pd.DataFrame(metric_rows)
    metric_df["DM_p_holm"] = np.nan
    for (station, freq), g in metric_df.groupby(["station", "freq"]):
        p = g["DM_p"].to_numpy(dtype=float)
        if np.isfinite(p).any():
            metric_df.loc[g.index, "DM_p_holm"] = holm(p)
    metric_df.to_csv(C.TAB_DIR / "results_overall.csv", index=False)
    pd.DataFrame(monthly_rows).drop_duplicates(
        subset=["station", "freq", "horizon_h", "framing", "model", "fold"]
    ).to_csv(C.TAB_DIR / "results_monthly.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(C.TAB_DIR / "tuning.csv", index=False)
    (C.TAB_DIR / "chosen_hyperparameters.json").write_text(json.dumps(hyperparams, indent=2))

    # intervals aggregate
    if interval_rows:
        iv = pd.DataFrame(interval_rows)
        agg = (
            iv.groupby(["station", "horizon_h", "framing", "kind"])
            .apply(lambda g: pd.Series({
                "coverage": np.average(g.coverage, weights=g.n),
                "width": np.average(g.width, weights=g.n),
                "n": int(g.n.sum()),
            }), include_groups=False)
            .reset_index()
        )
        agg.to_csv(C.TAB_DIR / "results_intervals.csv", index=False)

    # noise aggregate: first average folds within a seed, then summarise across seeds
    if noise_rows:
        nz = pd.DataFrame(noise_rows)
        per_seed = (
            nz.groupby(["station", "horizon_h", "model", "sigma", "seed"])
            .agg(MAE=("MAE", "mean"), skill=("skill_vs_persistence", "mean"))
            .reset_index()
        )
        agg = (
            per_seed.groupby(["station", "horizon_h", "model", "sigma"])
            .agg(
                n_seeds=("seed", "nunique"),
                MAE=("MAE", "mean"),
                skill=("skill", "mean"),
                skill_min_across_seeds=("skill", "min"),
                skill_max_across_seeds=("skill", "max"),
            )
            .reset_index()
        )
        agg.to_csv(C.TAB_DIR / "results_plan_noise.csv", index=False)

    if value_rows:
        pd.DataFrame(value_rows).to_csv(C.TAB_DIR / "results_value.csv", index=False)
    if resolution_rows:
        pd.DataFrame(resolution_rows).to_csv(C.TAB_DIR / "results_resolution.csv", index=False)

    # Save main-horizon hourly predictions (Ridge/GBM + one copy of benchmarks).
    frames = []
    for key, lst in preds_main.items():
        frames.append(pd.concat(lst, ignore_index=True))
    for key, lst in preds_base.items():
        frames.append(pd.concat(lst, ignore_index=True))
    preds_df = pd.concat(frames, ignore_index=True)
    preds_df.to_csv(
        C.PRED_DIR / "hourly_main_predictions.csv.gz", index=False, compression="gzip"
    )
    # Single source of truth for alert tables: shared module (also used by alerts CLI).
    alerts_df, trade_df = build_alert_tables(preds_df)
    alerts_df.to_csv(C.TAB_DIR / "results_alerts.csv", index=False)
    trade_df.to_csv(C.TAB_DIR / "results_alert_tradeoff.csv", index=False)
    print("experiment done", flush=True)


if __name__ == "__main__":
    run()
