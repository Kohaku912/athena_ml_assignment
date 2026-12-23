"""EDA, data-quality audit, and EDA figures/tables.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .data import load_dataset, quality_flags, total_run_length

INK = "#222222"
STATION_COLORS = {"ETTh1": "#1f77b4", "ETTh2": "#d62728"}
FONT = {"font.size": 10}


def _save(fig, name: str) -> None:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def quality_summary(name: str, df: pd.DataFrame, spm: int) -> dict:
    f = quality_flags(df, spm)
    day31_dates = 0
    day31_all_flat = 0
    for date, g in df.groupby(df.index.date):
        if date.day != 31:
            continue
        day31_dates += 1
        if (g.nunique() <= 1).all():
            day31_all_flat += 1
    # Longest stuck load run (implausible constant).
    longest = {"hours": 0, "channel": "", "start": "", "value": float("nan")}
    step_h = 0.25 if spm == 4 else 1.0
    for c in C.LOAD_COLS:
        s = df[c]
        run = total_run_length(s)
        limit = int(C.STUCK_LOAD_HOURS * spm)
        plausible_zero = (s == 0) & (s.name not in C.USEFUL_LOADS)
        bad = (run >= limit) & ~plausible_zero
        if bad.any():
            idx = run[bad].idxmax()
            h = float(run.loc[idx]) * step_h
            if h > longest["hours"]:
                longest = {
                    "hours": h,
                    "channel": c,
                    "start": str(idx),
                    "value": float(s.loc[idx]),
                }
    bad_share = float(f.bad_target.mean())
    return {
        "rows": int(len(df)),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "bad_target_hours": int(f.bad_target.sum()),
        "bad_target_share": round(bad_share, 4),
        "ot_stuck_hours": int(f.ot_stuck.sum()),
        "ot_spike_hours": int(f.ot_spike.sum()),
        "all_channels_flat_hours": int(f.all_channels_flat.sum()),
        "load_stuck_hours": int(f.load_stuck.sum()),
        "day31_dates": int(day31_dates),
        "day31_all_channel_flat_dates": int(day31_all_flat),
        "longest_stuck_hours": round(longest["hours"], 1),
        "longest_stuck_channel": longest["channel"],
        "longest_stuck_start": longest["start"],
        "longest_stuck_value": longest["value"],
    }


def persistence_curve(df: pd.DataFrame, bad: pd.Series, max_h: int = 48) -> pd.DataFrame:
    ot = df[C.TARGET]
    rows = []
    for h in range(1, max_h + 1):
        delta = ot.shift(-h) - ot
        valid = (~bad) & (~bad.shift(-h, fill_value=True)) & delta.notna()
        rows.append({"horizon_h": h, "MAE": float(delta[valid].abs().mean()), "n": int(valid.sum())})
    return pd.DataFrame(rows)


def run() -> None:
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)

    dfs = {}
    summaries, stat_rows, qual_rows = [], [], []
    for name in C.ALL_DATA:
        spm = C.DATASETS[name]["spm"]
        freq = C.DATASETS[name]["freq"]
        df = load_dataset(name)
        dfs[name] = df
        print(f"[EDA] {name}: {df.shape}", flush=True)
        stats = df.describe().T
        for col, r in stats.iterrows():
            stat_rows.append(
                {
                    "dataset": name,
                    "column": col,
                    "count": int(r["count"]),
                    "mean": float(r["mean"]),
                    "std": float(r["std"]),
                    "min": float(r["min"]),
                    "q25": float(r["25%"]),
                    "median": float(r["50%"]),
                    "q75": float(r["75%"]),
                    "max": float(r["max"]),
                    "negative_ratio": float((df[col] < 0).mean()),
                }
            )
        summaries.append({"dataset": name, "freq": freq, **df.describe().T[["mean", "std", "min", "max"]].to_dict()})
        q = quality_summary(name, df, spm)
        qual_rows.append({"dataset": name, "freq": freq, **q})
        print("   quality:", q, flush=True)

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(C.TAB_DIR / "eda_summary.csv", index=False)
    qual_df = pd.DataFrame(qual_rows)
    qual_df.to_csv(C.TAB_DIR / "eda_quality.csv", index=False)

    # Resolution identity: hourly values of ETTh == ETTm at :00.
    identity = {}
    for a, b in (("ETTh1", "ETTm1"), ("ETTh2", "ETTm2")):
        ha = dfs[a]
        hb = dfs[b].loc[dfs[b].index.minute == 0]
        common = ha.index.intersection(hb.index)
        identity[f"{a}=={b}_hourly"] = bool(
            len(common) == len(ha) and np.allclose(ha.loc[common].to_numpy(), hb.loc[common].to_numpy(), atol=1e-9)
        )
    print("[EDA] resolution identity:", identity, flush=True)

    # ---- Figure 1: OT overview ----
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True)
    for ax, name in zip(axes, C.HOURLY):
        df = dfs[name]
        ot = df[C.TARGET]
        ax.plot(ot.index, ot.values, color=STATION_COLORS[name], lw=0.55, alpha=0.55, label="hourly OT")
        ax.plot(ot.index, ot.rolling(24 * 14).mean(), color=INK, lw=1.4, label="14-day mean")
        ax.axvline(C.EVAL_START, color="#2ca02c", ls="--", lw=1.0)
        ax.text(C.EVAL_START, ax.get_ylim()[1], " evaluation year", va="top", ha="left", fontsize=8, color="#2ca02c")
        ax.set_ylabel("OT (degC)")
        ax.set_title(f"{name}: oil temperature, 2016-07 to 2018-06", loc="left", fontsize=11)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
    _save(fig, "fig_ot_overview.png")

    # ---- Figure 2: daily profile ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axes[0]
    for name in C.HOURLY:
        df = dfs[name]
        prof = df.groupby(df.index.hour)[C.TARGET].mean()
        ax.plot(prof.index, prof.values, marker="o", ms=3, color=STATION_COLORS[name], label=name)
    ax.set_xlabel("hour of day")
    ax.set_ylabel("mean OT (degC)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_title("Diurnal cycle of OT", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    for name in C.HOURLY:
        df = dfs[name]
        prof = df.groupby(df.index.month)[C.TARGET].mean()
        ax.plot(prof.index, prof.values, marker="o", ms=3, color=STATION_COLORS[name], label=name)
    ax.set_xlabel("month")
    ax.set_ylabel("mean OT (degC)")
    ax.set_xticks(range(1, 13))
    ax.set_title("Seasonal cycle of OT", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    _save(fig, "fig_seasonal_daily.png")

    # ---- Figure 3: persistence error by horizon ----
    pers = {}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for name in C.HOURLY:
        df = dfs[name]
        spm = 1
        bad = quality_flags(df, spm).bad_target
        pc = persistence_curve(df, bad)
        pers[name] = pc
        ax.plot(pc.horizon_h, pc.MAE, color=STATION_COLORS[name], label=name)
        for h in (6, 24):
            v = pc.loc[pc.horizon_h == h, "MAE"].iloc[0]
            ax.scatter([h], [v], color=STATION_COLORS[name], zorder=4)
            ax.annotate(f"{h}h: {v:.2f}", (h, v), textcoords="offset points", xytext=(4, 4), fontsize=8, color=STATION_COLORS[name])
    ax.axvline(24, color="#888888", ls=":", lw=1)
    ax.set_xlabel("horizon (hours)")
    ax.set_ylabel("persistence MAE (degC)")
    ax.set_title("Persistence error grows with horizon and peaks at 24 h", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "fig_persistence_horizon.png")

    # ---- Figure 4: autocorrelation of OT ----
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for name in C.HOURLY:
        s = dfs[name][C.TARGET]
        s = s - s.mean()
        lags = np.arange(1, 73)
        acf = [float(s.autocorr(lag=int(k))) for k in lags]
        ax.plot(lags, acf, color=STATION_COLORS[name], label=name)
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xlabel("lag (hours)")
    ax.set_ylabel("autocorrelation of OT")
    ax.set_title("OT autocorrelation: strong daily periodicity", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "fig_ot_acf.png")

    # ---- Figure 5: data-quality examples ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    ax = axes[0]
    d1 = dfs["ETTh1"].loc["2017-01-30":"2017-02-01"]
    ax.plot(d1.index, d1[C.TARGET], color=STATION_COLORS["ETTh1"], label="OT")
    ax2 = ax.twinx()
    ax2.plot(d1.index, d1["HUFL"], color="#7f7f7f", lw=1.0, ls="--", label="HUFL")
    ax.set_title("ETTh1: every channel frozen on the 31st", loc="left", fontsize=10)
    ax.set_ylabel("OT (degC)")
    ax2.set_ylabel("HUFL")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax = axes[1]
    d2 = dfs["ETTh2"].loc["2017-04-01":"2017-06-05"]
    ax.plot(d2.index, d2["MUFL"], color=STATION_COLORS["ETTh2"], lw=1.0, label="MUFL")
    ax.set_title("ETTh2: MUFL stuck for 1,025 h (42.7 days)", loc="left", fontsize=10)
    ax.set_ylabel("MUFL")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    _save(fig, "fig_data_quality.png")

    # ---- Findings JSON ----
    dev_end = C.EVAL_START - pd.Timedelta(days=1)
    findings = {"resolution_identity": identity, "quality": {r["dataset"]: r for r in qual_rows}}
    for name in C.HOURLY:
        df = dfs[name]
        ot = df[C.TARGET]
        bad = quality_flags(df, 1).bad_target
        dev = ot.loc[ot.index <= dev_end]
        dev_bad = bad.reindex(dev.index).fillna(False)
        thr = float(dev[~dev_bad].quantile(C.ALERT_QUANTILE))
        ev = ot.loc[(ot.index >= C.EVAL_START) & (ot.index < C.EVAL_END)]
        ev_bad = bad.reindex(ev.index).fillna(False)
        ev_valid = ev[~ev_bad]
        pc = pers[name].set_index("horizon_h")["MAE"]
        findings[name] = {
            "ot_mean": float(ot.mean()),
            "ot_std": float(ot.std()),
            "ot_min": float(ot.min()),
            "ot_max": float(ot.max()),
            "ot_max_time": str(ot.idxmax()),
            "ot_std_hourly_diff": float(ot.diff().std()),
            "mean_abs_change_6h": float((ot.shift(-6) - ot).abs().mean()),
            "mean_abs_change_24h": float((ot.shift(-24) - ot).abs().mean()),
            "seasonal_naive_mae": float((ot - ot.shift(24)).abs().mean()),
            "corr_ot_s2": float(np.corrcoef(ot.to_numpy(), (df["HUFL"] ** 2 + df["HULL"] ** 2).to_numpy())[0, 1]),
            "alert_threshold_dev_q95": thr,
            "eval_hours_above_threshold": int((ev_valid > thr).sum()),
            "eval_max_ot": float(ev_valid.max()),
            "persistence_mae_1h": float(pc.get(1, np.nan)),
            "persistence_mae_6h": float(pc.get(6, np.nan)),
            "persistence_mae_24h": float(pc.get(24, np.nan)),
            "persistence_min_h": int(pc.idxmin()),
        }
    (C.TAB_DIR / "eda_findings.json").write_text(json.dumps(findings, indent=2, ensure_ascii=False))
    print("[EDA] done", flush=True)


if __name__ == "__main__":
    run()
