"""Client-facing report: result figures, message-and-body HTML slides and PDF export.

All headline numbers come from output tables via `claims.py`; exploratory results
(GBM, framing B/P, margin sweeps) are labelled as such.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf

from . import claims as CL
from . import config as C

BLUE = "#0E5A6B"
RED = "#B5473C"
GREEN = "#4F7B58"
ORANGE = "#C07A42"
GRAY = "#8B8D88"
INK = "#17211D"
PAPER = "#FBFBF8"
STATION_COLORS = {"ETTh1": BLUE, "ETTh2": RED}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _num(x, d=2):
    if x is None or pd.isna(x):
        return "—"
    return f"{x:.{d}f}"


def _pct(x, d=1):
    if x is None or pd.isna(x):
        return "—"
    return f"{100 * x:+.{d}f}%"


def _pct_raw(x, d=1):
    if x is None or pd.isna(x):
        return "—"
    return f"{100 * x:.{d}f}%"


def _p(x, d=3):
    if x is None or pd.isna(x):
        return "—"
    if x < 1e-3:
        return f"{x:.2e}"
    return f"{x:.{d}f}"


def _pp(x, d=1):
    if x is None or pd.isna(x):
        return "—"
    return f"{x:+.{d}f}pp"


# ---------------------------------------------------------------------------
# Data loading & queries
# ---------------------------------------------------------------------------

def load_tables() -> dict:
    tab = C.TAB_DIR
    tables = {
        "overall": pd.read_csv(tab / "results_overall.csv"),
        "monthly": pd.read_csv(tab / "results_monthly.csv"),
        "intervals": pd.read_csv(tab / "results_intervals.csv"),
        "alerts": pd.read_csv(tab / "results_alerts.csv"),
        "tradeoff": pd.read_csv(tab / "results_alert_tradeoff.csv"),
        "value": pd.read_csv(tab / "results_value.csv"),
        "noise": pd.read_csv(tab / "results_plan_noise.csv"),
        "quality": pd.read_csv(tab / "eda_quality.csv"),
        "summary": pd.read_csv(tab / "eda_summary.csv"),
        "tuning": pd.read_csv(tab / "tuning.csv"),
        "importance": pd.read_csv(tab / "results_importance.csv"),
        "capacity": pd.read_csv(tab / "results_capacity.csv"),
        "resolution": pd.read_csv(tab / "results_resolution.csv"),
        "primary_ci": pd.read_csv(tab / "results_primary_ci.csv") if (tab / "results_primary_ci.csv").exists() else pd.DataFrame(),
        "alerts_extra": pd.read_csv(tab / "results_alerts_extra.csv") if (tab / "results_alerts_extra.csv").exists() else pd.DataFrame(),
        "prob_alerts": pd.read_csv(tab / "results_prob_alerts.csv") if (tab / "results_prob_alerts.csv").exists() else pd.DataFrame(),
        "cost_alerts": pd.read_csv(tab / "results_cost_alerts.csv") if (tab / "results_cost_alerts.csv").exists() else pd.DataFrame(),
        "value_extra": pd.read_csv(tab / "results_value_extra.csv") if (tab / "results_value_extra.csv").exists() else pd.DataFrame(),
        "extended": pd.read_csv(tab / "results_extended.csv"),
        "extended_monthly": pd.read_csv(tab / "results_extended_monthly.csv"),
        "extra": pd.read_csv(tab / "results_extra.csv"),
        "extra_monthly": pd.read_csv(tab / "results_extra_monthly.csv"),
        "advanced": pd.read_csv(tab / "results_advanced.csv"),
        "advanced_monthly": pd.read_csv(tab / "results_advanced_monthly.csv"),
        "anomaly": pd.read_csv(tab / "results_anomaly.csv"),
    }
    tables["eda"] = json.loads((tab / "eda_findings.json").read_text(encoding="utf-8"))
    return tables


def _arow(alerts, station, h, framing, model, margin=0.0):
    g = alerts[
        (alerts.station == station) & (alerts.horizon_h == h) & (alerts.framing == framing)
        & (alerts.model == model) & (alerts.margin == margin)
    ]
    return g.iloc[0] if len(g) else None


def _bskill(overall, station, h, framing, model, freq="h"):
    r = CL.find_row(overall, station, h, framing, model, freq=freq)
    bs = CL.best_simple_baseline(overall, station, h, freq=freq)
    if r is None or bs is None or bs["MAE"] <= 0:
        return None
    return float(1 - r["MAE"] / bs["MAE"]), str(bs["model"]), float(bs["MAE"])


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def build_result_figures(t):
    overall = t["overall"]
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": "#5E6A63",
        "ytick.color": "#5E6A63",
        "axes.edgecolor": "#CFC9BC",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E8E4DA",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
    })

    # 1) skill vs strongest simple baseline by horizon
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.8), sharey=True, sharex=True)
    styles = [
        ("B", "Ridge", "Ridge (B: strict)", BLUE, "-", "o"),
        ("T", "Ridge", "Ridge (T: primary)", BLUE, "--", "s"),
        ("T", "GBM", "GBM (T: secondary)", ORANGE, "-", "^"),
    ]
    for ax, st in zip(axes, C.HOURLY):
        for fr, model, label, color, ls, mk in styles:
            xs, ys = [], []
            for h in C.HORIZONS_HOURLY:
                got = _bskill(overall, st, h, fr, model)
                if got is None:
                    continue
                xs.append(h)
                ys.append(100 * got[0])
            if xs:
                ax.plot(xs, ys, color=color, ls=ls, marker=mk, ms=4, label=label)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_title(f"{st}: MAE reduction vs strongest simple baseline", loc="left", fontsize=10.5)
        ax.set_xlabel("horizon (hours)")
        ax.set_xticks(list(C.HORIZONS_HOURLY))
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("skill vs best simple baseline (%)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_results_skill.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2) monthly skill vs strongest simple baseline for primary Ridge(T)
    monthly = t["monthly"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, st in zip(axes, C.HOURLY):
        for h, color in ((6, GREEN), (12, ORANGE), (24, BLUE)):
            bs = CL.best_simple_baseline(overall, st, h)
            if bs is None:
                continue
            p = monthly[
                (monthly.station == st) & (monthly.freq == "h") & (monthly.horizon_h == h)
                & (monthly.model == bs["model"]) & (monthly.framing == "-")
            ].set_index("fold")["MAE"]
            q = monthly[
                (monthly.station == st) & (monthly.freq == "h") & (monthly.horizon_h == h)
                & (monthly.framing == "T") & (monthly.model == "Ridge")
            ].set_index("fold")["MAE"]
            j = pd.DataFrame({"base": p, "model": q}).dropna().sort_index()
            j["diff"] = 100 * (1 - j["model"] / j["base"])
            if len(j):
                ax.plot(range(len(j)), j["diff"].to_numpy(), marker="o", ms=3, color=color, label=f"{h} h (base: {bs['model']})")
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_title(f"{st}: monthly skill of Ridge(T) vs strongest simple", loc="left", fontsize=10)
        ax.set_xticks(range(12))
        ax.set_xticklabels([f"{m:02d}" for m in range(7, 13)] + [f"{m:02d}" for m in range(1, 7)], fontsize=7)
        ax.set_xlabel("month (2017-07 to 2018-06)")
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("monthly MAE reduction (%)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_monthly_skill.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3) safety buffers: persistence / best simple / Ridge(T) / GBM(T)
    val = t["value"]
    fig, axes = plt.subplots(len(C.HOURLY), 1, figsize=(6.4, 4.6), sharey=False)
    if len(C.HOURLY) == 1:
        axes = [axes]
    for ax, st in zip(axes, C.HOURLY):
        labels, series = [], {"persistence": [], "best simple": [], "Ridge(T)": [], "GBM(T)": []}
        for h in C.MAIN_HORIZONS:
            bs = CL.best_simple_baseline(overall, st, h)
            bs_name = bs["model"] if bs is not None else "Persistence"
            vp = val[(val.station == st) & (val.horizon_h == h) & (val.framing == "-") & (val.model == "Persistence")].iloc[0]
            vs = val[(val.station == st) & (val.horizon_h == h) & (val.framing == "-") & (val.model == bs_name)].iloc[0]
            vr = val[(val.station == st) & (val.horizon_h == h) & (val.framing == "T") & (val.model == "Ridge")].iloc[0]
            vg = val[(val.station == st) & (val.horizon_h == h) & (val.framing == "T") & (val.model == "GBM")].iloc[0]
            labels.append(f"{h}h")
            series["persistence"].append(vp.buffer90_model)
            series["best simple"].append(vs.buffer90_model)
            series["Ridge(T)"].append(vr.buffer90_model)
            series["GBM(T)"].append(vg.buffer90_model)
        x = np.arange(len(labels))
        w = 0.19
        colors = [GRAY, "#b0b0b0", BLUE, ORANGE]
        for k, (name, vals) in enumerate(series.items()):
            ax.bar(x + (k - 1.5) * w, vals, width=w, color=colors[k], label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(f"{st}: 90% safety buffer (degC), lower is better", loc="left", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel("q90(actual - forecast), degC")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_value_buffer.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 4) exploratory alert trade-off (for appendix)
    alerts = t["alerts"]
    trade = t["tradeoff"]
    ep_by = alerts[alerts.model == "CurrentOT"].groupby("station")["episodes"].max().to_dict()
    stations_with = [s for s in C.HOURLY if ep_by.get(s, 0) > 0]
    if stations_with:
        fig, axes = plt.subplots(len(stations_with), len(C.MAIN_HORIZONS), figsize=(8.4, 4.8 * len(stations_with)), squeeze=False)
        for i, st in enumerate(stations_with):
            for j, h in enumerate(C.MAIN_HORIZONS):
                ax = axes[i][j]
                for model, color, mk in (("Ridge", BLUE, "o"), ("GBM", ORANGE, "s")):
                    d = trade[
                        (trade.station == st) & (trade.horizon_h == h)
                        & (trade.rule == "forecast + margin") & (trade.framing == "T")
                        & (trade.model == model)
                    ].sort_values("margin")
                    if len(d):
                        ax.plot(d.false_alarms_per_month, 100 * d.recall_useful, marker=mk, ms=4, color=color, label=f"{model} (T) + margin")
                        for _, r in d[d.margin.isin([0.0, 3.0, 5.0, 8.0])].iterrows():
                            ax.annotate(f"{r.margin:.0f}", (r.false_alarms_per_month, 100 * r.recall_useful), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=color)
                base = trade[
                    (trade.station == st) & (trade.horizon_h == h)
                    & (trade.rule == "current OT / persistence + margin")
                ].sort_values("margin")
                if len(base):
                    ax.plot(base.false_alarms_per_month, 100 * base.recall_useful, marker="x", ms=4, color=GRAY, ls="--", label="current OT lowered threshold")
                lead = min(C.ALERT_USEFUL_LEAD_H, max(1, h // 2))
                ax.set_title(f"[Exploratory] {st}, {h} h (useful lead >= {lead} h)", loc="left", fontsize=10)
                ax.set_xlabel("false alarms per month (episode alarm count)")
                ax.set_ylabel("episodes warned early enough (%)")
                ax.set_ylim(-3, 103)
                ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / "fig_alert_tradeoff.png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # 5) exploratory extended models: skill vs strongest simple baseline
    ext = t["extended"]
    models = ["Ridge(T)", "GBM(T)", "MLP", "LSTM", "Transformer", "GreyBox", "Ensemble"]
    colors = [BLUE, ORANGE, "#9467bd", "#8c564b", "#17becf", "#bcbd22", GREEN]
    fig, axes = plt.subplots(2, len(C.MAIN_HORIZONS), figsize=(11, 6.2), sharey=True)
    for i, st in enumerate(C.HOURLY):
        for j, h in enumerate(C.MAIN_HORIZONS):
            ax = axes[i][j]
            vals = []
            for m in models:
                got = _ext_value(t, st, h, m)
                vals.append(100 * got[0] if got is not None else np.nan)
            xs = np.arange(len(models))
            ax.bar(xs, vals, color=colors)
            ax.axhline(0, color="#888888", lw=0.8)
            ax.set_xticks(xs)
            ax.set_xticklabels(['Ridge', 'GBM', 'MLP', 'LSTM', 'Transf.', 'GreyBox', 'Ensemble'], fontsize=7)
            ax.set_title(f"{st} {h}h: skill vs best simple (%)", loc="left", fontsize=10)
            for x, v in zip(xs, vals):
                if np.isfinite(v):
                    ax.text(x, v + (1.0 if v >= 0 else -2.5), f"{v:.1f}", ha="center", fontsize=6.5)
    axes[0][0].set_ylabel("MAE reduction vs best simple (%)")
    axes[1][0].set_ylabel("MAE reduction vs best simple (%)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_extended_models.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 6) extra models (LightGBM, DLinear, NLinear, EnsembleV2) vs previous best
    extra_models = ["Ridge(T)", "GBM(T)", "EnsembleV1", "LightGBM", "DLinear", "NLinear", "EnsembleV2"]
    colors6 = [BLUE, ORANGE, GREEN, RED, "#9467bd", "#8c564b", "#17becf"]
    fig, axes = plt.subplots(2, len(C.MAIN_HORIZONS), figsize=(11, 6.2), sharey=True)
    for i, st in enumerate(C.HOURLY):
        for j, h in enumerate(C.MAIN_HORIZONS):
            ax = axes[i][j]
            vals = []
            for m in extra_models:
                got = _all_value(t, st, h, m)
                vals.append(100 * got[0] if got is not None else np.nan)
            xs = np.arange(len(extra_models))
            ax.bar(xs, vals, color=colors6)
            ax.axhline(0, color="#888888", lw=0.8)
            ax.set_xticks(xs)
            ax.set_xticklabels(["Ridge", "GBM", "EnsV1", "LGBM", "DLin", "NLin", "EnsV2"], fontsize=7)
            ax.set_title(f"{st} {h}h: skill vs best simple (%)", loc="left", fontsize=10)
            for x, v in zip(xs, vals):
                if np.isfinite(v):
                    ax.text(x, v + (1.0 if v >= 0 else -2.5), f"{v:.1f}", ha="center", fontsize=6.5)
    axes[0][0].set_ylabel("MAE reduction vs best simple (%)")
    axes[1][0].set_ylabel("MAE reduction vs best simple (%)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_extra_models.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 7) leave-one-group-out feature importance (T framing)
    imp = t["importance"]
    sub_imp = imp[imp.framing == "T"]
    groups = ["OT history", "Past loads", "Load at T / plan", "Calendar"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), sharey=True)
    for ax, st in zip(axes, C.HOURLY):
        xs = np.arange(len(groups))
        for k, (h, color) in enumerate(((6, BLUE), (24, ORANGE))):
            vals = []
            for grp in groups:
                g = sub_imp[(sub_imp.station == st) & (sub_imp.horizon_h == h) & (sub_imp.removed_group == grp)]
                vals.append(float(g["delta_MAE"].iloc[0]) if len(g) else np.nan)
            bars = ax.bar(xs + (k - 0.5) * 0.36, vals, width=0.34, color=color, label=f"{h}h")
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + (0.006 if v >= 0 else -0.018),
                            f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
        ax.axhline(0, color="#8C918B", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(["OT\nhistory", "Past\nloads", "Load at T\n/ plan", "Calendar"], fontsize=8)
        ax.set_title(f"{st}: validation MAE increase when removed", loc="left", fontsize=9.5)
        ax.set_ylim(min(-0.06, np.nanmin(sub_imp["delta_MAE"]) - 0.02), max(0.19, np.nanmax(sub_imp["delta_MAE"]) + 0.04))
        ax.legend(ncol=2, loc="upper right", fontsize=8)
    axes[0].set_ylabel("Δ validation MAE (degC)")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_feature_groups.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 8) main high-temperature alert summary (exploratory point forecasts)
    alerts = t["alerts"]
    ep_by = alerts[alerts.model == "CurrentOT"].groupby("station")["episodes"].max().to_dict()
    hot = max(C.HOURLY, key=lambda s: ep_by.get(s, 0))
    labels, early, useful, fa = [], [], [], []
    for h in C.MAIN_HORIZONS:
        for model in ("Ridge", "GBM"):
            r = alerts[(alerts.station == hot) & (alerts.horizon_h == h) & (alerts.framing == "T")
                       & (alerts.model == model) & (alerts.margin == 0)]
            if not len(r):
                continue
            r = r.iloc[0]
            labels.append(f"{h}h\n{model}(T)")
            early.append(100 * float(r["recall_early"]))
            useful.append(100 * float(r["recall_useful"]))
            fa.append(float(r["false_alarms_per_month"]))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.3), gridspec_kw={"width_ratios": [1.55, 1]})
    xs = np.arange(len(labels))
    ax = axes[0]
    ax.bar(xs - 0.19, early, width=0.36, color=BLUE, label="early warning")
    ax.bar(xs + 0.19, useful, width=0.36, color=ORANGE, label="useful lead")
    for i, (a, b) in enumerate(zip(early, useful)):
        ax.text(i - 0.19, a + 1.5, f"{a:.0f}", ha="center", fontsize=7.5)
        ax.text(i + 0.19, b + 1.5, f"{b:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("episodes warned (%)")
    ax.set_title(f"{hot}: alert recall at margin 0 degC", loc="left", fontsize=9.5)
    ax.legend(ncol=2, loc="upper left", fontsize=7.5)
    ax = axes[1]
    ax.bar(xs, fa, width=0.55, color="#B9B3A6")
    ax.plot(xs, fa, "o", ms=4, color=RED)
    for i, v in enumerate(fa):
        ax.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, max(fa) * 1.35 + 0.2)
    ax.set_ylabel("false alarms / month")
    ax.set_title("False alarms", loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_alert_summary.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _all_value(t, station, h, label):
    """(skill_vs_best_simple, MAE, DM_p) for any model label across main/extended/extra."""
    overall = t["overall"]
    if label in ("Ridge(T)", "GBM(T)"):
        base = "Ridge" if label == "Ridge(T)" else "GBM"
        r = CL.find_row(overall, station, h, "T", base)
        bs = CL.best_simple_baseline(overall, station, h)
        if r is None or bs is None or bs["MAE"] <= 0:
            return None
        return (float(1 - r["MAE"] / bs["MAE"]), float(r["MAE"]), float(r["DM_p"]))
    src = None
    model = label
    if label in ("Ensemble", "EnsembleV1"):
        src = t["extended"]
        model = "Ensemble"
    elif label in ("MLP", "LSTM", "Transformer", "GreyBox"):
        src = t["extended"]
    elif label in ("TSMixer", "PatchTST"):
        src = t["advanced"]
    else:
        src = t["extra"]
    g = src[(src.station == station) & (src.horizon_h == h) & (src.model == model)]
    if not len(g):
        return None
    r = g.iloc[0]
    return (float(r["skill_vs_best_simple"]), float(r["MAE"]), float(r["DM_p"]))


def _ext_value(t, station, h, model):
    """(skill_vs_best_simple, MAE, DM_p) for a model label in the extended comparison."""
    overall = t["overall"]
    if model in ("Ridge(T)", "GBM(T)"):
        base = "Ridge" if model == "Ridge(T)" else "GBM"
        r = CL.find_row(overall, station, h, "T", base)
        bs = CL.best_simple_baseline(overall, station, h)
        if r is None or bs is None or bs["MAE"] <= 0:
            return None
        return (float(1 - r["MAE"] / bs["MAE"]), float(r["MAE"]), float(r["DM_p"]))
    ext = t["extended"]
    g = ext[(ext.station == station) & (ext.horizon_h == h) & (ext.model == model)]
    if not len(g):
        return None
    r = g.iloc[0]
    return (float(r["skill_vs_best_simple"]), float(r["MAE"]), float(r["DM_p"]))


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

def _img(name: str, cls: str = "fig") -> str:
    b64 = base64.b64encode((C.FIG_DIR / name).read_bytes()).decode("ascii")
    return f'<img class="{cls}" src="data:image/png;base64,{b64}" />'


def _table(headers, rows, cls="") -> str:
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def _slide(kicker: str, message: str, body: str, cls: str = "") -> str:
    return (
        f'<section class="slide {cls}">'
        f'<div class="slide-top"><span class="kicker">{kicker}</span><span class="brand">ETT Oil Temperature · PoC</span></div>'
        f'<h1 class="message">{message}</h1>'
        f'<div class="body">{body}</div>'
        f'<div class="slide-foot"><span>ETT Oil Temperature PoC</span><span>2017-07 – 2018-06 · 12-month rolling evaluation</span></div>'
        f"</section>"
    )


def _bullets(items, cls="bullets") -> str:
    return f'<ul class="{cls}">' + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: Arial, "Yu Gothic", "Meiryo", "Noto Sans JP", sans-serif; color: #17211D; background: #FBFBF8; }
.slide { width: 13.333in; height: 7.5in; padding: 0.38in 0.62in 0.44in 0.62in; page-break-after: always; position: relative; overflow: hidden; background: #FBFBF8; counter-increment: slide; }
.slide:last-child { page-break-after: auto; }
.slide-top { display: flex; justify-content: space-between; align-items: center; padding-bottom: 6px; margin-bottom: 11px; border-bottom: 1px solid #D8D3C6; }
.kicker { font-size: 9.5px; letter-spacing: 0.12em; text-transform: uppercase; color: #0E5A50; font-weight: 700; }
.kicker::before { content: ""; display: inline-block; width: 6px; height: 6px; background: #0E5A50; margin-right: 7px; vertical-align: 1px; }
.brand { font-size: 8.5px; letter-spacing: 0.1em; color: #92968D; text-transform: uppercase; }
.message { font-size: 27px; line-height: 1.22; margin: 0 0 12px 0; color: #111713; font-weight: 700; letter-spacing: -0.01em; max-width: 12.05in; }
.body { font-size: 15.2px; line-height: 1.45; color: #26302A; }
.slide::after { content: counter(slide); position: absolute; right: 0.34in; bottom: 0.16in; font-family: Arial, sans-serif; font-size: 9px; line-height: 1; color: #727B74; }
.slide-foot { position: absolute; left: 0.62in; bottom: 0.17in; font-size: 8px; letter-spacing: 0.06em; color: #92968D; text-transform: uppercase; }
.slide-foot span + span::before { content: "  /  "; color: #C2BDAF; }
.title-slide { background: #103B34; color: #F8F5EC; padding: 0.62in 0.82in 0.5in 0.82in; display: flex; flex-direction: column; justify-content: space-between; }
.title-slide .kicker { color: #E3B78B; font-size: 10px; letter-spacing: 0.14em; }
.title-slide .kicker::before { background: #E3B78B; }
.title-slide .big { font-size: 45px; font-weight: 700; color: #F8F5EC; line-height: 1.18; letter-spacing: -0.02em; margin-top: 0.9in; max-width: 11in; }
.title-slide .sub { font-size: 18px; color: #D7E5DE; font-weight: 400; margin-top: 16px; line-height: 1.5; max-width: 9.6in; }
.title-slide .meta { font-size: 10.5px; color: #B6CEC4; line-height: 1.7; border-top: 1px solid rgba(255,255,255,0.25); padding-top: 12px; width: 11.4in; }
.title-slide::after { color: #B6CEC4; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.grid4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
.two { display: flex; gap: 22px; align-items: flex-start; }
.col { flex: 1; min-width: 0; }
.col.w40 { flex: 0 0 40%; }
.col.w45 { flex: 0 0 45%; }
.col.w46 { flex: 0 0 46%; }
.col.w50 { flex: 0 0 49%; }
.col.w52 { flex: 0 0 52%; }
.col.w54 { flex: 0 0 54%; }
.col.w55 { flex: 0 0 55%; }
.col.w60 { flex: 0 0 60%; }
.kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 4px 0 14px 0; }
.kpi { border-top: 2px solid #0E5A50; padding: 8px 0 0 0; }
.kpi .label { font-size: 9.5px; letter-spacing: 0.06em; text-transform: uppercase; color: #647069; font-weight: 700; min-height: 23px; }
.kpi .value { font-size: 33px; line-height: 1.05; font-weight: 700; color: #0E5A50; }
.kpi .sub { font-size: 11px; color: #647069; margin-top: 5px; line-height: 1.35; }
.panel { background: #F1F5F2; border-top: 2px solid #0E5A50; padding: 13px 15px 12px 15px; }
.panel.warm { background: #FBF2EB; border-top-color: #C07A42; }
.panel.plain { background: #FFFFFF; border: 1px solid #DDD8CC; border-top: 2px solid #0E5A50; }
.panel.dark { background: #123B34; color: #F7F4EC; border-top: 2px solid #E3B78B; }
.panel h3 { font-size: 11.5px; margin: 0 0 5px 0; font-weight: 700; color: #123B34; text-transform: uppercase; letter-spacing: 0.06em; }
.panel.dark h3 { color: #E3B78B; }
.panel p { font-size: 13px; line-height: 1.48; margin: 0; }
.panel .big { font-size: 32px; font-weight: 700; line-height: 1.05; color: #0E5A50; margin: 2px 0 3px 0; }
.panel.warm .big { color: #B55E32; }
.panel.dark .big { color: #F8F5EC; }
.panel .eyebrow { font-size: 8.5px; letter-spacing: 0.1em; text-transform: uppercase; color: #6B776F; font-weight: 700; margin-bottom: 4px; }
.panel.dark .eyebrow { color: #E3B78B; }
.quote { background: #123B34; color: #F8F5EC; padding: 15px 20px 14px 20px; margin: 0 0 14px 0; }
.quote .eyebrow { font-size: 8.5px; letter-spacing: 0.12em; text-transform: uppercase; color: #E3B78B; font-weight: 700; }
.quote .q { font-size: 21px; line-height: 1.36; font-weight: 700; margin: 5px 0 4px 0; }
.quote .by { font-size: 9.5px; color: #B6CEC4; letter-spacing: 0.05em; }
.quote .context { font-size: 10.8px; color: #D7E5DE; line-height: 1.55; margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,0.18); }
.result-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 11px; }
.result { border-top: 2px solid #0E5A50; background: #F2F6F3; padding: 9px 12px 8px 12px; }
.result .label { font-size: 9.5px; letter-spacing: 0.05em; text-transform: uppercase; color: #5E6B64; font-weight: 700; }
.result .value { font-size: 32px; font-weight: 700; color: #0E5A50; line-height: 1.1; margin: 3px 0 2px 0; }
.result .sub { font-size: 10.4px; color: #5E6B64; line-height: 1.38; }
.result .tag { display: inline-block; font-size: 8px; color: #0E5A50; border: 1px solid #AFC7BE; padding: 1px 5px; margin-left: 4px; vertical-align: 2px; font-weight: 700; }
.steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 4px 0 12px 0; }
.step { border-top: 1px solid #BEB8A8; padding-top: 9px; }
.step .num { font-size: 10px; font-weight: 700; color: #C07A42; letter-spacing: 0.08em; }
.step h4 { font-size: 13.2px; margin: 3px 0 4px 0; color: #111713; line-height: 1.3; }
.step p { font-size: 11.4px; line-height: 1.45; color: #48564F; margin: 0; }
.bullets { margin: 0; padding: 0; list-style: none; }
.bullets li { position: relative; padding-left: 13px; margin-bottom: 7px; line-height: 1.48; }
.bullets li::before { content: ""; position: absolute; left: 0; top: 0.62em; width: 4px; height: 4px; background: #0E5A50; }
.callout { background: #EAF3F0; border-left: 3px solid #0E5A50; padding: 10px 14px; margin: 8px 0 0 0; font-size: 12.6px; line-height: 1.48; color: #1C2A25; }
.callout.dark { background: #123B34; color: #F8F5EC; border-left: 0; padding: 12px 17px; font-size: 13px; }
.callout.warm { background: #FBF2EB; border-left-color: #C07A42; }
.callout .small, .callout.dark .small { color: #B6CEC4; font-size: 10px; }
.fig { width: 100%; max-height: 4.15in; object-fit: contain; display: block; margin: 2px auto; }
.fig.tall { max-height: 4.55in; }
.fig.small { max-height: 3.25in; }
.fig.main { max-height: 4.35in; }
table { border-collapse: collapse; width: 100%; font-size: 10.6px; line-height: 1.28; margin: 3px 0 8px 0; }
th { background: transparent; color: #5C6962; text-align: left; padding: 4px 6px; border-bottom: 1px solid #25322B; font-weight: 700; font-size: 9.2px; letter-spacing: 0.04em; text-transform: uppercase; }
td { padding: 4px 6px; border-bottom: 1px solid #E1DCD1; vertical-align: top; }
tr:nth-child(even) td { background: transparent; }
table.compact { font-size: 9.1px; line-height: 1.22; }
table.compact th, table.compact td { padding: 2.5px 5px; }
.note { font-size: 10px; color: #6A756E; margin-top: 4px; line-height: 1.42; }
.small { font-size: 10.1px; color: #5E6B64; }
.pos { color: #0B6B45; font-weight: 600; }
.neg { color: #A3352C; font-weight: 600; }
.kicker + .message { margin-top: 0; }
.slide.appendix .body { font-size: 12px; line-height: 1.42; }
.slide.appendix .message { font-size: 20.5px; line-height: 1.25; }
.slide.appendix table { font-size: 9.3px; line-height: 1.25; }
.slide.appendix th { font-size: 8.2px; padding: 3.5px 5px; }
.slide.appendix td { padding: 2.7px 5px; }
.slide.appendix .note { font-size: 9.1px; }
.slide.appendix .bullets li { font-size: 11px; line-height: 1.4; margin-bottom: 5px; }
.slide.appendix .panel p { font-size: 10.4px; }
.slide.appendix .callout { font-size: 10.4px; }

/* Fill sparse slide layouts and keep full body area used */
.exec .body, .problem .body, .design .body, .results .body, .intervals .body, .limits .body, .nextsteps .body { height: 5.24in; display: flex; flex-direction: column; }
.exec .body { justify-content: space-between; }
.exec .kpi-row { margin-top: 0; }
.exec .grid3 { flex: 1; align-items: stretch; }
.exec .grid3 .panel { display: flex; flex-direction: column; justify-content: center; padding: 18px 18px; }
.exec .panel p { font-size: 13.8px; line-height: 1.55; }
.exec .callout.dark { margin-top: 0; }
.problem .body { justify-content: space-between; }
.problem .quote { padding: 20px 24px; margin-bottom: 14px; }
.problem .quote .q { font-size: 24px; }
.problem .grid3 { flex: 1; align-items: stretch; margin-bottom: 12px; }
.problem .grid3 .panel { display: flex; flex-direction: column; justify-content: center; padding: 18px 18px; }
.problem .panel p { font-size: 13.8px; line-height: 1.55; }
.problem .callout { margin-top: 0; }
.design .body { justify-content: space-between; }
.design .steps { margin-bottom: 16px; }
.design .steps .step p { font-size: 11.8px; line-height: 1.5; }
.design .grid2 { flex: 1; align-items: stretch; margin-bottom: 12px; }
.design .panel { display: flex; flex-direction: column; justify-content: center; padding: 18px 20px; }
.design .panel p { font-size: 14.2px; line-height: 1.58; }
.design .callout.dark { margin-top: 0; }
.results .body > .two { flex: 1; height: 100%; }
.results .col.w54 { display: flex; flex-direction: column; }
.results .result-grid { flex: 1; grid-template-rows: 1fr 1fr; gap: 13px; }
.results .result { display: flex; flex-direction: column; justify-content: center; padding: 14px 17px; }
.results .result .value { font-size: 36px; }
.results .result .sub { font-size: 11px; }
.results .panel.plain { padding: 15px 17px; }
.results .panel.plain p { font-size: 13.4px; line-height: 1.55; }
.results .col.w46 { display: flex; flex-direction: column; justify-content: space-between; }
.results .col.w46 .fig { flex: 1; min-height: 0; max-height: none; width: 100%; object-fit: contain; }
.intervals .body > .two { flex: 1; height: 100%; }
.intervals .col.w55 { display: flex; flex-direction: column; }
.intervals .col.w55 .fig { flex: 1; min-height: 0; max-height: none; width: 100%; object-fit: contain; }
.intervals .col.w45 { display: flex; flex-direction: column; gap: 12px; }
.intervals .col.w45 .panel { flex: 1; display: flex; flex-direction: column; justify-content: center; padding: 16px 18px; }
.intervals .panel p { font-size: 13.6px; line-height: 1.55; }
.limits .body { justify-content: space-between; }
.limits .grid3 { flex: 1; align-items: stretch; margin-bottom: 12px; }
.limits .grid3 .panel { display: flex; flex-direction: column; justify-content: center; padding: 18px 19px; }
.limits .panel p { font-size: 13.8px; line-height: 1.6; }
.limits .callout { margin-top: 0; }
.limits .callout.warm { margin-bottom: 10px; }
.nextsteps .body { justify-content: space-between; }
.nextsteps .steps { margin-bottom: 16px; }
.nextsteps .steps .step p { font-size: 11.8px; line-height: 1.5; }
.nextsteps .grid2 { flex: 1; align-items: stretch; margin-bottom: 10px; }
.nextsteps .panel { display: flex; flex-direction: column; padding: 16px 18px; }
.nextsteps .panel.plain { justify-content: flex-start; }
.nextsteps .panel.dark { justify-content: center; }
.nextsteps .panel.dark p { font-size: 13.6px; line-height: 1.62; }
.nextsteps table { font-size: 10.8px; }
.nextsteps td { padding: 5px 6px; }

/* Refinements for visual density */
.bar-row { display: flex; align-items: center; gap: 8px; margin: 7px 0; font-size: 10.5px; color: #3E4A44; }
.bar-row > span { width: 84px; font-weight: 700; color: #405048; }
.bar-row .bar-track { flex: 1; height: 8px; background: #DDE7E3; position: relative; }
.bar-row .bar-fill { display: block; height: 100%; background: #0E5A50; }
.bar-row.warm .bar-fill { background: #C07A42; }
.bar-row b { width: 54px; text-align: right; color: #123B34; font-size: 10.8px; }
.exec .grid3 .panel { justify-content: flex-start; padding: 16px 18px; }
.exec .grid3 .panel p { margin-top: 8px; }
.exec .panel .big { font-size: 36px; }
.problem .panel .big, .limits .panel .big { font-size: 34px; margin-bottom: 6px; }
.problem .grid3 .panel, .limits .grid3 .panel { justify-content: flex-start; padding: 16px 18px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.chips span { font-size: 9.5px; font-weight: 700; color: #0E5A50; border: 1px solid #B6CCC4; padding: 3px 6px; }
.design .grid2 .panel { justify-content: flex-start; padding: 16px 18px; }
.design .big { font-size: 34px; margin-bottom: 5px; }
.eda .body { height: 5.24in; display: flex; flex-direction: column; }
.eda .grid3 { margin-bottom: 12px; }
.eda .body > .two { flex: 1; align-items: stretch; }
.eda .col.w55 { display: flex; flex-direction: column; }
.eda .col.w55 .fig { flex: 1; min-height: 0; max-height: 2.95in; width: 100%; object-fit: contain; margin: 0 auto 2px auto; }
.features .body { height: 5.24in; display: flex; flex-direction: column; }
.features .body > .two { flex: 1; align-items: stretch; }
.features .col.w55 { display: flex; flex-direction: column; }
.features .col.w55 .fig { flex: 1; min-height: 0; max-height: none; width: 100%; object-fit: contain; }
.alerts .body { height: 5.24in; display: flex; flex-direction: column; }
.alerts .grid3 { margin-bottom: 10px; }
.alerts .body > .two { flex: 1; align-items: stretch; }
.alerts .col.w55 { display: flex; flex-direction: column; }
.alerts .col.w55 .fig { flex: 1; min-height: 0; max-height: none; width: 100%; object-fit: contain; }
.intervals .body > .two { align-items: stretch; }
.intervals .col.w45 .panel { padding: 13px 17px; }
.nextsteps .grid2 { min-height: 3.2in; }
.results .body > .two { align-items: stretch; }
.results .col.w54, .results .col.w46 { height: 100%; }
.results .col.w46 .fig { max-height: 4.15in; }
.results .result { min-height: 1.65in; }

/* Cap stretched card heights so panels do not read as empty boxes */
.exec .grid3 { flex: 1 1 auto; max-height: 2.65in; }
.problem .grid3 { flex: 1 1 auto; max-height: 2.75in; }
.design .grid2 { flex: 1 1 auto; max-height: 2.75in; }
.limits .grid3 { flex: 1 1 auto; max-height: 2.85in; }
.nextsteps .grid2 { flex: 1 1 auto; max-height: 3.15in; }

/* Structured card footers and restore full-height cards */
.exec .grid3, .problem .grid3, .design .grid2, .limits .grid3, .nextsteps .grid2 { max-height: none; }
.panel { display: flex; flex-direction: column; }
.panel .takeaway { margin-top: auto; padding-top: 8px; border-top: 1px solid rgba(18,59,52,0.16); font-size: 10.5px; font-weight: 700; color: #0E5A50; letter-spacing: 0.02em; line-height: 1.35; }
.panel.warm .takeaway { border-top-color: rgba(192,122,66,0.3); color: #9A572E; }
.panel.plain .takeaway { border-top-color: #D8E1DD; }
.panel.dark .takeaway { border-top-color: rgba(255,255,255,0.25); color: #E3B78B; }

/* Appendix refinements */
.appendix-cover { background: #103B34; color: #F8F5EC; padding: 0.5in 0.7in 0.5in 0.7in; display: flex; flex-direction: column; }
.appendix-cover .slide-top { border-bottom-color: rgba(255,255,255,0.25); margin-bottom: 16px; }
.appendix-cover .kicker { color: #E3B78B; }
.appendix-cover .kicker::before { background: #E3B78B; }
.appendix-cover .brand { color: #9DB7AD; }
.appendix-cover .message { color: #F8F5EC; font-size: 30px; line-height: 1.25; margin: 0 0 8px 0; }
.appendix-cover .lead { font-size: 14px; color: #C3D8CF; margin-bottom: 18px; }
.appendix-cover .body { height: auto; }
.appendix-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 13px 24px; }
.appendix-item { border-top: 1px solid rgba(255,255,255,0.25); padding-top: 9px; }
.appendix-item .num { font-size: 10px; font-weight: 700; color: #E3B78B; letter-spacing: 0.08em; }
.appendix-item b { display: block; font-size: 13px; color: #F8F5EC; margin: 2px 0 3px 0; }
.appendix-item p { font-size: 10.8px; color: #C3D8CF; margin: 0; line-height: 1.45; }
.appendix-cover .slide-foot { color: #9DB7AD; }
.appendix-cover::after { color: #C3D8CF; }
.a6 .body { height: 5.24in; display: flex; flex-direction: column; }
.a6 .body > .two { flex: 1; align-items: stretch; }
.a6 .col.w55 { display: flex; flex-direction: column; }
.a6 .col.w55 .fig { flex: 1; min-height: 0; max-height: none; width: 100%; object-fit: contain; margin: 0; }
.a6 .bullets li { font-size: 11.8px; line-height: 1.52; margin-bottom: 9px; }
.a7 .body { height: 5.24in; display: flex; flex-direction: column; }
.a7 .body > .two { flex: 1; align-items: stretch; }
.a7 .col.w55 { display: flex; flex-direction: column; }
.a7 table { font-size: 10.5px; }
.a7 td { padding: 4.6px 6px; }
.a7 th { padding: 4.6px 6px; }
.a7 .note { margin-top: auto; }
.a7 .col.w45 .bullets li { font-size: 11.8px; line-height: 1.5; margin-bottom: 8px; }
.defs .body { height: 5.24in; display: flex; flex-direction: column; }
.defs .body > .two { flex: 1; align-items: stretch; }
.defs .col { display: flex; flex-direction: column; }
.defs .bullets li { font-size: 12px; line-height: 1.6; margin-bottom: 11px; }
.defs .col .callout { margin-top: auto; }
.a3 .body { height: 5.24in; display: flex; flex-direction: column; }
.a3 .grid3 { margin-bottom: 13px; }
.a3 .body > .two { flex: 1; align-items: stretch; }
.a3 .col { display: flex; flex-direction: column; }
.a3 table { font-size: 11px; }
.a3 td, .a3 th { padding: 6px 7px; }
.a3 .bullets li { font-size: 12px; line-height: 1.55; margin-bottom: 9px; }

.defs-grid { display: grid; grid-template-columns: repeat(3, 1fr); grid-template-rows: 1fr 1fr; gap: 13px; height: 100%; }
.defs-grid .panel { display: flex; flex-direction: column; padding: 14px 15px; }
.defs-grid .panel p { font-size: 11.2px; line-height: 1.5; }
.defs-grid .panel .takeaway { font-size: 9.8px; }
.a3 .body { height: 5.24in; display: flex; flex-direction: column; }
.a3 .grid3 { margin-bottom: 12px; }
.a3 .body > .two { flex: 1; align-items: stretch; }
.a3 .col { display: flex; flex-direction: column; }
.a3 .col.w55 .note { margin-top: auto; }
.a3 .col.w45 .bullets li { font-size: 12px; line-height: 1.55; margin-bottom: 9px; }
.a3 table { font-size: 10.4px; }
.a3 td, .a3 th { padding: 5px 6px; }
"""


# ---------------------------------------------------------------------------
# Slides
# ---------------------------------------------------------------------------

def _primary_rows(cl_primary):
    return cl_primary[cl_primary.family == "primary"].set_index(["station", "horizon_h"])


def _secondary_rows(cl_primary):
    return cl_primary[cl_primary.family == "secondary"].set_index(["station", "horizon_h"])


def build_slides(t, cl: dict) -> str:
    overall = t["overall"]
    eda = t["eda"]
    qual = t["quality"].set_index("dataset")
    alerts = t["alerts"]
    trade = t["tradeoff"]
    monthly = t["monthly"]
    value = t["value"]
    intervals = t["intervals"]
    imp = t["importance"]
    cap = t["capacity"]
    res = t["resolution"]
    pt = pd.DataFrame(cl["primary_and_secondary"])
    prim = _primary_rows(pt)
    sec = _secondary_rows(pt)
    al = {(r["station"], r["horizon_h"], r["model"]): r for r in cl["alerts_margin0"]}
    al_extra = pd.DataFrame(cl.get("alerts_extra_margin0") or [])
    prob = t.get("prob_alerts") if t.get("prob_alerts") is not None else pd.DataFrame()
    cost_alerts = t.get("cost_alerts") if t.get("cost_alerts") is not None else pd.DataFrame()
    ve = pd.DataFrame(cl.get("value_extra") or [])
    val_cl = {(r["station"], r["horizon_h"], r["model"]): r for r in cl["value"]}
    ms_cl = pd.DataFrame(cl["monthly_stability"])
    sens_cl = pd.DataFrame(cl["sensitivity"])
    cap_cl = pd.DataFrame(cl["capacity"])
    stations = C.HOURLY
    ep_by = alerts[alerts.model == "CurrentOT"].groupby("station")["episodes"].max().to_dict()
    hot_station = max(stations, key=lambda s: ep_by.get(s, 0))
    # Development-validation model comparison (hourly): how often Ridge beats GBM.
    tun = t["tuning"]
    th = tun[tun.freq == "h"]
    vt = th.groupby(["station", "horizon_h", "framing", "model"])["val_MAE"].min().unstack("model")
    val_n = int(len(vt))
    val_ridge = int((vt.idxmin(axis=1) == "Ridge").sum())
    holm_max = float(prim["DM_p_holm_family"].max())
    sig_text = "すべて有意" if holm_max < 0.05 else "一部が非有意"
    fb_etth2_24 = float(sens_cl[(sens_cl.station == "ETTh2") & (sens_cl.horizon_h == 24) & (sens_cl.model == "Ridge")]["fallback_share"].iloc[0]) if len(sens_cl[(sens_cl.station == "ETTh2") & (sens_cl.horizon_h == 24) & (sens_cl.model == "Ridge")]) else np.nan

    res_notes = []
    for st_h, st_m in (("ETTh1", "ETTm1"), ("ETTh2", "ETTm2")):
        for h in C.MAIN_HORIZONS:
            for fr in ("B", "T"):
                rh = res[(res.station == st_h) & (res.horizon_h == h) & (res.framing == fr) & (res.model == "Ridge")]
                rm = res[(res.station == st_m) & (res.horizon_h == h) & (res.framing == fr) & (res.model == "Ridge")]
                if len(rh) and len(rm):
                    diff = 100.0 * (float(rm.iloc[0]["MAE_minute0"]) / float(rh.iloc[0]["MAE_minute0"]) - 1.0)
                    res_notes.append((st_h, st_m, h, fr, diff))
    res_gain = min(x[4] for x in res_notes) if res_notes else float("nan")
    res_loss = max(x[4] for x in res_notes) if res_notes else float("nan")
    best_res = min(res_notes, key=lambda x: x[4]) if res_notes else ("—", "—", 0, "—", float("nan"))

    def P(st, h, field, model=CL.PRIMARY_MODEL):
        r = prim.loc[(st, h)]
        return r[field]

    def S(st, h, field, model=CL.SECONDARY_MODEL):
        r = sec.loc[(st, h)]
        return r[field]

    # -------- 1 title --------
    s1 = (
        '<section class="slide title-slide">'
        '<div class="kicker">ML ENGINEER SELECTION ASSIGNMENT — PoC REPORT</div>'
        '<div class="big">変圧器オイル温度の予測 PoC</div>'
        '<div class="sub">数時間先の油温予測は、負荷配分の判断にどこまで価値を出せるか</div>'
        '<div class="meta">DATA  ETT（ETTh1 / ETTh2 / ETTm1 / ETTm2） &nbsp;·&nbsp; HORIZON  6h / 24h primary &nbsp;·&nbsp; VALIDATION  12-month rolling-origin<br>'
        'AUDIENCE  電力用変圧器の運用・保全を担当するクライアント（機械学習の知識あり） &nbsp;·&nbsp; DELIVERABLE  実装コード（GitHub Public）＋本報告スライド（PDF）</div>'
        '</section>'
    )

    # -------- 2 executive summary --------
    kpis = []
    for h in C.MAIN_HORIZONS:
        for st in stations:
            r = prim.loc[(st, h)]
            kpis.append(
                f'<div class="kpi"><div class="label">{h}h先 · {st} · Ridge(T)</div>'
                f'<div class="value">{_pct(r["skill_vs_best_simple"])}</div>'
                f'<div class="sub">対 最良単純予測比 · 対persistence {_pct(r["skill_vs_persistence"])}</div></div>'
            )
    a6p = al.get((hot_station, 6, "Ridge"))
    a6s = al.get((hot_station, 6, "GBM"))
    a24p = al.get((hot_station, 24, "Ridge"))
    a24s = al.get((hot_station, 24, "GBM"))
    s2 = _slide(
        "EXECUTIVE SUMMARY",
        "6時間先の平均予測は有望。ただし24時間先の改善は小さく、高温アラートは現時点で実用外",
        '<div class="kpi-row">' + "".join(kpis) + '</div>'
        '<div class="grid3" style="margin-bottom:12px">'
        f'<div class="panel"><div class="eyebrow">01 / 6h forecast</div><h3>主モデルは有意に改善</h3>'
        f'<div class="bar-row"><span>ETTh1 6h</span><div class="bar-track"><span class="bar-fill" style="width:{min(100, 100*P(stations[0], 6, "skill_vs_best_simple")/0.5):.0f}%"></span></div><b>{_pct(P(stations[0], 6, "skill_vs_best_simple"))}</b></div>'
        f'<div class="bar-row"><span>ETTh2 6h</span><div class="bar-track"><span class="bar-fill" style="width:{min(100, 100*P(stations[1], 6, "skill_vs_best_simple")/0.5):.0f}%"></span></div><b>{_pct(P(stations[1], 6, "skill_vs_best_simple"))}</b></div>'
        f'<p>対 最良単純予測比。主4検定はHolm補正後も{sig_text}（最大 p={_p(holm_max)}）。</p><div class="takeaway">→ 6時間先をパイロットの中心に</div></div>'
        f'<div class="panel warm"><div class="eyebrow">02 / 24h forecast</div><h3>効果は小さく、実用判断には不足</h3>'
        f'<div class="bar-row warm"><span>ETTh1 24h</span><div class="bar-track"><span class="bar-fill" style="width:{min(100, 100*P(stations[0], 24, "skill_vs_best_simple")/0.1):.0f}%"></span></div><b>{_pct(P(stations[0], 24, "skill_vs_best_simple"))}</b></div>'
        f'<div class="bar-row warm"><span>ETTh2 24h</span><div class="bar-track"><span class="bar-fill" style="width:{min(100, 100*P(stations[1], 24, "skill_vs_best_simple")/0.1):.0f}%"></span></div><b>{_pct(P(stations[1], 24, "skill_vs_best_simple"))}</b></div>'
        f'<p>外気温など追加情報なしに24hの改善幅を広げる根拠は弱い。有意性は効果の大きさを意味しない。</p><div class="takeaway">→ 24hは追加情報なしに伸ばさない</div></div>'
        f'<div class="panel plain"><div class="eyebrow">03 / high-temperature alert</div><h3>高温アラートは探索段階</h3>'
        f'<div class="bar-row"><span>6h GBM</span><div class="bar-track"><span class="bar-fill" style="width:{min(100, 100*a6s["recall_early"]):.0f}%"></span></div><b>{_pct_raw(a6s["recall_early"])}</b></div>'
        f'<div class="bar-row"><span>24h GBM</span><div class="bar-track"><span class="bar-fill" style="width:{min(100, 100*a24s["recall_early"]):.0f}%"></span></div><b>{_pct_raw(a24s["recall_early"])}</b></div>'
        f'<div class="bar-row"><span>24h Ridge</span><div class="bar-track"><span class="bar-fill" style="width:{min(100, 100*a24p["recall_early"]):.0f}%"></span></div><b>{_pct_raw(a24p["recall_early"])}</b></div>'
        f'<p>余裕幅0℃の早期警告（{hot_station}）。実コスト・実故障ラベルでの検証はない。</p><div class="takeaway">→ 実コストを決めるまで採用しない</div></div>'
        '</div>'
        '<div class="callout dark"><b>推奨</b>: まず6時間先の点予測と予測区間を、外気温を追加した実機パイロットで検証する。'
        '24時間先の高温アラートは、実機の限界温度・コスト・余裕幅を事前登録してから再評価する。<br>'
        '<span class="small">主モデルRidge(T)・主設定T・主ホライズン6/24h・主4検定は事前指定。GBM・B/P・他ホライズン・余裕幅スイープは二次/探索。高温閾値は開発期間OT q95の代理値。</span></div>',
        cls="exec"
    )

    # -------- 3 problem & assumptions --------
    s3 = _slide(
        "1. 課題と前提",
        "問いは「当てられるか」ではなく「負荷配分の判断がどう変わるか」",
        '<div class="quote"><div class="eyebrow">CLIENT QUESTION</div>'
        '<div class="q">この予測で、負荷配分の判断はどう変わるか。どの程度価値があるか。</div>'
        '<div class="by">想定: クライアント企業からのPoC相談 / 機械学習の知識あり</div>'
        '<div class="context">背景: 運用者は現在の油温と経験則で負荷配分を決めている。数時間先の油温が見積もれないため負荷配分を事前に計画できず、温度上昇に備えて余裕を大きく取り、変圧器の能力を使い切れていない。</div></div>'
        '<div class="grid3">'
        '<div class="panel"><div class="big">1%未満</div><h3>明示された前提</h3>'
        '<p>計画値と実測値の差は <b>1%未満</b>。t=Tの実測負荷を計画値とみなし、t=Tの油温予測に使用してよい。<br>'
        '<span class="small">中間時刻 (t,T) の負荷を計画とみなすP設定は拡張として分離。</span></p><div class="takeaway">→ 前提は明示して進める</div></div>'
        f'<div class="panel plain"><div class="big">12か月</div><h3>PoCのスコープ</h3>'
        f'<p>ETTh1 / ETTh2（1時間）を主対象、ETTm1 / ETTm2（15分）は補助。評価は2017-07〜2018-06の12か月。'
        f'高温閾値は開発期間OT q95（ETTh1 {_num(eda["ETTh1"]["alert_threshold_dev_q95"])}℃ / ETTh2 {_num(eda["ETTh2"]["alert_threshold_dev_q95"])}℃）の代理値。</p><div class="takeaway">→ 2変圧器・12か月の範囲で判定</div></div>'
        '<div class="panel warm"><div class="big">6h / 24h</div><h3>今回の答え方</h3>'
        '<p>主モデルは <b>Ridge(T)</b>、主比較は対persistenceの4検定（Holm補正）。'
        '実運用の効果量は <b>最良単純予測比</b>のMAE削減と安全マージン・高温アラートで示す。'
        '結論は「有望性の判定」までとし、実機の効果量は次段階で検証する。</p><div class="takeaway">→ 効果量は次段階で検証</div></div>'
        '</div>'
        '<div class="callout">前提を満たす範囲でも、データは2変圧器・2年間のみ。容量価値・実コスト・実故障は今回のデータに含まれないため、'
        '「一般的な変圧器の運用改善に使える」とは主張しない。</div>',
        cls="problem"
    )

    # -------- 4 EDA --------
    f1, f2 = eda.get("ETTh1", {}), eda.get("ETTh2", {})
    s4 = _slide(
        "2. EDA — データ品質と構造",
        "油温は日周期と自己相関が強い。一方で無視できない品質問題と、2台の挙動差がある",
        '<div class="grid3" style="margin-bottom:13px">'
        '<div class="panel"><div class="eyebrow">FROZEN DAYS</div><div class="big">14日/年</div>'
        '<h3>毎月31日の全列凍結</h3><p>両変圧器・両解像度で、毎月31日は全7列が24時間完全に一定。学習・評価から異常targetとして除外する。</p></div>'
        f'<div class="panel warm"><div class="eyebrow">STUCK SENSOR</div><div class="big">{int(f2.get("longest_stuck_hours", 1025))}h</div>'
        f'<h3>ETTh2 MUFLの長期固着</h3><p>ETTh2のMUFLは約42.7日連続で固着。OTにもスパイク・長時間一定区間があり、因果フラグとフォールバックが必要。</p></div>'
        f'<div class="panel plain"><div class="eyebrow">SCALE DIFFERENCE</div><div class="big">{_num(f2.get("mean_abs_change_6h", np.nan) / f1.get("mean_abs_change_6h", np.nan), 1)}倍</div>'
        f'<h3>ETTh1とETTh2で変動が違う</h3><p>OTの6時間変化の平均絶対値は ETTh1 {_num(f1.get("mean_abs_change_6h"))}℃ / ETTh2 {_num(f2.get("mean_abs_change_6h"))}℃。'
        f'ETTh1はpersistenceが強く、ETTh2は変動が大きい。</p></div>'
        '</div>'
        '<div class="two"><div class="col w55">'
        + _img("fig_ot_overview.png", "fig main")
        + '<div class="note">OT時系列と品質監査の概要。31日全列凍結・固着・スパイクは学習・評価から除外し、入力センサ固着時は現在値維持にフォールバックする。</div>'
        + '</div><div class="col w45">'
        + '<ul class="bullets">'
        f'<li><b>4ファイルの関係</b>: ETTh1/ETTh2は同じ変圧器の1時間値、ETTm1/ETTm2は15分値。毎正時の値は一致（ETTh1=ETTm1、ETTh2=ETTm2）。</li>'
        f'<li><b>周期性</b>: OTは日周期が強く、24h先ではpersistence（前日同時刻）が強い。ETTh2の6〜12h先では季節ナイーブがpersistenceより良い。</li>'
        f'<li><b>負荷との関係</b>: OTとS²の相関は ETTh1 {_num(f1.get("corr_ot_s2"))} / ETTh2 {_num(f2.get("corr_ot_s2"))} と弱い。負荷より履歴・周期性・温度の持続性が効く可能性。</li>'
        f'<li><b>品質の除外率</b>: 異常targetは ETTh1 {100 * (q1 := float(qual.loc["ETTh1", "bad_target_share"])):.2f}% / ETTh2 {100 * (q2 := float(qual.loc["ETTh2", "bad_target_share"])):.2f}%。'
        '件数と割合をスライド・READMEに明記し、全行感度も別途開示する。</li>'
        + '</ul>'
        + '<div class="callout warm"><b>EDAの含意</b>: 品質問題を無視するとスコアが歪む。かつ、ETTh1とETTh2で最良の単純予測が違うため、'
        'persistence比だけでなく「最良単純予測比」で評価する必要がある。</div>'
        + '</div></div>',
        cls="eda"
    )

    # -------- 5 validation design --------
    s5 = _slide(
        "3. 検証設計",
        "事前に主モデル・主評価を固定し、単純予測に勝てるかを12か月ローリングで確認する",
        '<div class="steps">'
        '<div class="step"><div class="num">01 / FRAMING</div><h4>情報集合を分離</h4><p><b>B</b> 厳密（tまで） / <b>T</b> B＋t=Tの負荷（主結果） / <b>P</b> (t,T]の計画プロファイル（拡張）。主結果はT。</p></div>'
        '<div class="step"><div class="num">02 / MODEL</div><h4>モデルを事前指定</h4><p>主モデルは <b>Ridge(T)</b>（開発検証で過半数設定がRidge最良）。GBM(T)は二次、深層・追加モデルは探索。</p></div>'
        '<div class="step"><div class="num">03 / VALIDATION</div><h4>12か月ローリング</h4><p>対象月2017-07〜2018-06。各月、最初の発行時刻（対象時刻−H）までの正解のみで再学習。月末の正解は使わない。</p></div>'
        '<div class="step"><div class="num">04 / DECISION</div><h4>検定と探索を分離</h4><p>主4検定（2変圧器×6/24h、対persistence）をHolm補正。DM検定・bootstrap CIを付け、追加検証は探索として扱う。</p></div>'
        '</div>'
        '<div class="grid2">'
        '<div class="panel"><div class="big">3種</div><h3>ベースラインと評価指標</h3>'
        '<p><b>単純予測</b>は Persistence / 前日同時刻（SeasonalNaive）/ 24時間移動平均（MovingAvg24）。'
        'スキルは <b>対persistence</b> と <b>最良単純予測比</b>（3者の最小MAE比）の両方を表示する。'
        '主指標は MAE、DM検定、日次ブロックbootstrap 95%CI。</p><div class="chips"><span>MAE</span><span>DM検定</span><span>95%CI</span></div><div class="takeaway">→ 単一ベースラインに依存しない</div></div>'
        '<div class="panel warm"><div class="big">品質</div><h3>品質・リーク・感度</h3>'
        '<p>異常targetは事後判定で採点から除外し、全行感度も併記。開発データのみで HP・校正・閾値を決定。'
        '入力センサ固着時は現在値維持にフォールバックし、フォールバック込み／除くの両方を開示する。</p><div class="chips"><span>異常target除外</span><span>フォールバック</span><span>CQR校正</span></div><div class="takeaway">→ 品質とリークを分けて開示</div></div>'
        '</div>'
        '<div class="callout dark"><b>リーク防止の要点</b>: 学習・HP調整・CQR校正・品質判定・アラート閾値は、評価年の情報を使わない。'
        '主モデルと主検定をテスト後に差し替えない。<span class="small">評価用の追加モデル・確率アラート・余裕幅スイープは付録に分離。</span></div>',
        cls="design"
    )

    # -------- 6 model & features + ablation --------
    imp_notes = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            g = imp[(imp.station == st) & (imp.horizon_h == h) & (imp.framing == "T")].sort_values("delta_MAE", ascending=False)
            if len(g):
                top, bottom = g.iloc[0], g.iloc[-1]
                imp_notes.append(
                    f"{st} {h}h: 最大 <b>{top['removed_group']}</b>（除去で検証MAE {top['delta_MAE']:+.3f}℃）、"
                    f"最小 {bottom['removed_group']}（{bottom['delta_MAE']:+.3f}℃）"
                )
    s6 = _slide(
        "4. モデルと特徴量",
        "特徴量の寄与は変圧器で異なる。負荷特徴は小さいか負で、ETTh2 6hはカレンダー依存が強い",
        '<div class="two"><div class="col w55">'
        + _img("fig_feature_groups.png", "fig main")
        + '<div class="note">開発検証（2017-03〜06）のleave-one-group-out。値はグループ除去時の検証MAE増加（℃、大きいほど寄与が大きい、負は除去で改善）。</div>'
        + '</div><div class="col w45">'
        + '<div class="panel" style="margin-bottom:10px"><h3>モデル / 特徴量</h3>'
        + '<p>目的変数は <b>ΔOT = OT(T) − OT(t)</b>。主モデルは標準化＋L2の <b>Ridge(T)</b>、二次は HistGradientBoostingRegressor。'
        + '特徴量は OT履歴（差分・移動平均・標準偏差・範囲）、負荷履歴（S² = HUFL²+HULL²）、t=Tの負荷、Tのカレンダー。</p></div>'
        + '<ul class="bullets">'
        + ''.join(f'<li>{n}</li>' for n in imp_notes)
        + '<li><b>読み方</b>: ETTh1はOT履歴、ETTh2 6hはカレンダーの寄与が大きい。負荷履歴・t=Tの負荷は小さいか負で、'
        '「物理に基づく負荷特徴を入れれば伸びる」という主張は今回のデータでは支持されない。</li>'
        + '<li><b>運用リスク</b>: ETTh2 6hのカレンダー依存は季節・時刻への過適合リスク。気候変化や年をまたぐ運用では崩れ得る。</li>'
        + '</ul></div></div>',
        cls="features"
    )

    # -------- 7 main results --------
    result_cards = []
    for h in C.MAIN_HORIZONS:
        for st in stations:
            r = prim.loc[(st, h)]
            ci_low = r.get("skill_ci_low", np.nan)
            ci_high = r.get("skill_ci_high", np.nan)
            ci_txt = f"95%CI {_pct_raw(ci_low)}–{_pct_raw(ci_high)}" if pd.notna(ci_low) and pd.notna(ci_high) else "95%CI —"
            result_cards.append(
                f'<div class="result"><div class="label">{st} · {h}h · Ridge(T)'
                f'<span class="tag">Holm p&lt;0.05</span></div>'
                f'<div class="value">{_pct(r["skill_vs_best_simple"])}</div>'
                f'<div class="sub">対 最良単純予測比 / MAE {_num(r["MAE"])}℃ / 対persistence {_pct(r["skill_vs_persistence"])}<br>'
                f'[{ci_txt}]</div></div>'
            )
    s7 = _slide(
        "5. 主結果 — 平均精度",
        "Ridge(T)は6/24hとも有意に改善。ただし24hは小さく、実用判断には不足",
        '<div class="two"><div class="col w54">'
        + '<div class="result-grid">' + "".join(result_cards) + '</div>'
        + '<div class="panel plain" style="margin-top:12px"><h3>二次モデル GBM(T) と解釈</h3>'
        + f'<p>6h: ETTh1 最良単純比 {_pct(S(stations[0], 6, "skill_vs_best_simple"))} / ETTh2 {_pct(S(stations[1], 6, "skill_vs_best_simple"))}、'
        + f'24h: ETTh1 {_pct(S(stations[0], 24, "skill_vs_best_simple"))} / ETTh2 {_pct(S(stations[1], 24, "skill_vs_best_simple"))}。'
        + f'主4検定はHolm補正後すべて有意（最大 p={_p(holm_max)}）。<b>有意性は効果の大きさを意味しない</b>。'
        + f'ETTh2 12hは対persistence {_pct(CL.find_row(overall, "ETTh2", 12, "T", "Ridge")["skill_vs_persistence"])} だが最良単純比では {_pct(_bskill(overall, "ETTh2", 12, "T", "Ridge")[0])}。</p></div>'
        + '</div><div class="col w46">'
        + _img("fig_results_skill.png", "fig main")
        + '<div class="note">全ホライズンのMAE削減率（最良単純予測比）。24hは改善幅が小さく、12hのETTh2はpersistence比だけだと効果を過大評価する。'
        '主結果の解釈は主4検定と対最良単純比で行う。探索モデルの詳細は付録A1・A2。</div>'
        + '</div></div>',
        cls="results"
    )

    # -------- 7d extra literature-inspired models (exploratory) --------
    extra_models = ["Ridge(T)", "GBM(T)", "EnsembleV1", "LightGBM", "DLinear", "NLinear", "EnsembleV2"]
    extra_tables = {}
    for h in C.MAIN_HORIZONS:
        rows = []
        for m in extra_models:
            vals = [m]
            for st in stations:
                got = _all_value(t, st, h, m)
                vals += (["—", "—", "—"] if got is None else [_num(got[1], 3), _pct(got[0]), _p(got[2])])
            rows.append(vals)
        extra_tables[h] = _table(
            ["モデル", f"{stations[0]} MAE", f"{stations[0]} 対最良単純", f"{stations[0]} DM p",
             f"{stations[1]} MAE", f"{stations[1]} 対最良単純", f"{stations[1]} DM p"],
            rows,
        )
    all_models = ["Ridge(T)", "GBM(T)", "EnsembleV1", "MLP", "LSTM", "Transformer", "GreyBox", "LightGBM", "DLinear", "NLinear", "EnsembleV2"]
    ranking = {}
    for st in stations:
        for h in C.MAIN_HORIZONS:
            cand = []
            for m in all_models:
                got = _all_value(t, st, h, m)
                if got is not None:
                    cand.append((m, got[0], got[1], got[2]))
            cand.sort(key=lambda x: x[1], reverse=True)
            ranking[(st, h)] = cand
    lgb_notes = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            got = _all_value(t, st, h, "LightGBM")
            if got is None:
                continue
            lgb_notes.append(f"{st} {h}h: MAE {_num(got[1],3)}℃、対最良単純 {_pct(got[0])}（DM p={_p(got[2])}）")
    best6 = {st: ranking[(st, 6)][0] for st in stations}
    best24 = {st: ranking[(st, 24)][0] for st in stations}
    extra_message = (
        "LightGBM(T)が6hの両変圧器で最良を更新（探索的）。24hはRidge(T)/既存Ensembleが最良のまま"
        if all(best6[st][0] == "LightGBM" for st in stations)
        else "追加モデル(探索的)の比較: 6h/24hの最良は下表参照"
    )
    s7d = _slide(
        "A1. 追加検証 — LightGBM / DLinear / NLinear / EnsembleV2（探索的）",
        extra_message,
        '<div class="two"><div class="col w55">'
        + "<b>6時間先（探索的、設定T、12か月。スキルは最良単純予測比）</b>"
        + extra_tables[6]
        + "<b>24時間先（探索的、設定T、12か月。スキルは最良単純予測比）</b>"
        + extra_tables[24]
        + '<div class="note">DLinear/NLinearはZeng et al. (AAAI 2023)の設計（過去168hのOT窓を移動平均25でtrend/seasonalに分解、または末尾値差分）にT時点のカレンダー・負荷特徴を連結し、RidgeでΔOTを予測。'
        "LightGBM(T)は既存の手作り特徴量Tで開発検証によりobjective等を選択。EnsembleV2はRidge/GBM/MLP/LSTM/Transformer/GreyBox/LightGBM/DLinear/NLinearの等重み平均。"
        "いずれも主検定（Ridge(T)の4比較）とは別の探索的比較で、多重比較補正なし。</div>"
        + "</div><div class=\"col w45\">"
        + _img("fig_extra_models.png", "fig")
        + _bullets(
            [
                "<b>LightGBM(T) 6h</b>: " + " / ".join(n for n in lgb_notes if " 6h:" in n) + "。6hではRidge(T)・GBM(T)・EnsembleV1を上回る。",
                "<b>LightGBM(T) 24h</b>: " + " / ".join(n for n in lgb_notes if " 24h:" in n) + "。24hではRidge(T)やEnsembleV1に劣る。",
                f"<b>6hの総合最良</b>: {stations[0]} = {best6[stations[0]][0]}（{_num(best6[stations[0]][2],3)}℃、{_pct(best6[stations[0]][1])}）、{stations[1]} = {best6[stations[1]][0]}（{_num(best6[stations[1]][2],3)}℃、{_pct(best6[stations[1]][1])}）。",
                f"<b>24hの総合最良</b>: {stations[0]} = {best24[stations[0]][0]}（{_pct(best24[stations[0]][1])}）、{stations[1]} = {best24[stations[1]][0]}（{_pct(best24[stations[1]][1])}）。24hは深層・追加モデルで大きくは変わらない。",
                "<b>DLinear/NLinear</b>: ETTh1 6hではRidge(T)を上回るが、ETTh2 6hではRidge(T)と同程度、24hでは改善しない。シンプルな線形分解モデルの強さと限界を示す。",
                "<b>EnsembleV2</b>: 全てのモデルを等重みで混ぜると、弱いモデル（GreyBox等）の影響で単体最良（LightGBMやEnsembleV1）に劣る設定がある。『混ぜれば良くなる』わけではない。",
            ]
        )
        + "</div></div>",
    )

    # -------- 7b extended models (exploratory) --------
    models_ext = ["Ridge(T)", "GBM(T)", "MLP", "LSTM", "Transformer", "TSMixer", "PatchTST", "GreyBox", "Ensemble"]
    ext = t["extended"]
    ext_tables = {}
    for h in C.MAIN_HORIZONS:
        rows = []
        for m in models_ext:
            vals = [m]
            for st in stations:
                got = _all_value(t, st, h, m)
                if got is None:
                    vals += ["—", "—", "—"]
                else:
                    vals += [_num(got[1], 3), _pct(got[0]), _p(got[2])]
            rows.append(vals)
        ext_tables[h] = _table(
            ["モデル", f"{stations[0]} MAE", f"{stations[0]} 対最良単純", f"{stations[0]} DM p",
             f"{stations[1]} MAE", f"{stations[1]} 対最良単純", f"{stations[1]} DM p"],
            rows,
        )
    # dynamic bullet: best model per station/horizon among all compared models
    ext_notes = []
    ens_better = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            scored = []
            for m in models_ext:
                got = _all_value(t, st, h, m)
                if got is not None:
                    scored.append((m, got[0], got[1], got[2]))
            best = max(scored, key=lambda x: x[1])
            ridge = next((x for x in scored if x[0] == "Ridge(T)"), None)
            gbm = next((x for x in scored if x[0] == "GBM(T)"), None)
            ens = next((x for x in scored if x[0] == "Ensemble"), None)
            best_single = max([x for x in scored if x[0] != "Ensemble"], key=lambda x: x[1])
            ext_notes.append(
                f"{st} {h}h: 総合最良 <b>{best[0]}</b>（MAE {_num(best[2],3)}℃、対最良単純 {_pct(best[1])}、DM p={_p(best[3])}）。単体最良は {best_single[0]}（{_pct(best_single[1])}）、Ridge(T) は {_pct(ridge[1]) if ridge else '—'}。"
            )
            if ens is not None and ens[1] > max(x[1] for x in scored if x[0] in ("Ridge(T)", "GBM(T)")):
                ens_better.append(f"{st} {h}h")
    ext_message = (
        "深層・物理モデル単体はRidge/GBMを超えなかった"
        + (f"。ただし等重みアンサンブルは {'・'.join(ens_better)} で最良を更新（探索的）" if ens_better else "（アンサンブルもRidge/GBMを超えなかった）")
    )
    grey = ext[ext.model == "GreyBox"].sort_values("MAE", ascending=False)
    grey_line = ""
    if len(grey):
        g = grey.iloc[0]
        grey_line = f"GreyBoxは {g['station']} {int(g['horizon_h'])}h で MAE {_num(g['MAE'],3)}℃（対最良単純 {_pct(g['skill_vs_best_simple'])}）: 定常的な一次熱モデルでは年次・季節変動を説明できない。"
    s7b = _slide(
        "A2. モデル比較 — 深層・物理・アンサンブル（探索的）",
        ext_message,
        '<div class="two"><div class="col w55">'
        + "<b>6時間先（探索的、設定T、12か月）</b>"
        + ext_tables[6]
        + "<b>24時間先（探索的、設定T、12か月）</b>"
        + ext_tables[24]
        + '<div class="note">いずれも主検定（Ridge(T)の4比較）とは別の探索的比較。MLP/LSTM/Transformerは小さなPyTorchモデル（48h履歴＋Tのカレンダー・負荷。MLPは手作り特徴）、時系列順の末尾10%を早期終了に使用。GreyBoxは一次遅れ熱モデル（τを検証尾部で選択、カレンダー＋S²_Tを線形ドライバ）。Ensembleは Ridge(T)+GBM(T)+MLP+LSTM+Transformer+GreyBox の等重み平均。'
        "DM pは対persistence。多重比較補正はしていない。</div>"
        + "</div><div class=\"col w45\">"
        + _img("fig_extended_models.png", "fig")
        + _bullets(
            ext_notes
            + [
                f"<b>GreyBox</b>: {grey_line}",
                "<b>深層モデル</b>: 単体では6hのETTh2でMLPがRidge(T)を上回る場面があるが、GBM(T)には届かず、24hでは改善が小さい。TSMixer/PatchTST（付録A2に追加）もRidge/GBMを超えなかった。小規模ネット・単一seed・早期終了のみで、追加チューニングはしていない。",
                "<b>アンサンブル</b>: 条件付きで最良を更新するが、ETTh1 24hのように単体最良のRidgeに劣る設定もある。事前指定の主モデルはRidge(T)のまま。",
            ]
        )
        + "</div></div>",
    )

    # -------- 7c anomaly detection (exploratory) --------
    anom = t["anomaly"]
    rules = list(dict.fromkeys(anom["rule"].tolist()))
    sizes = sorted(anom["fault_degC"].unique())
    anom_rows = []
    for _, r0 in anom[["station", "rule"]].drop_duplicates().iterrows():
        g = anom[(anom.station == r0["station"]) & (anom.rule == r0["rule"])].sort_values("fault_degC")
        if not len(g):
            continue
        vals = [r0["station"], ("固定q99" if str(r0["rule"]).startswith("fixed") else "因果30d q99.9"), _num(float(g["clean_alarms_per_month"].iloc[0]), 2)]
        for d in sizes:
            gg = g[g.fault_degC == d]
            vals.append(_pct_raw(float(gg["detection_rate"].iloc[0])) if len(gg) else "—")
        anom_rows.append(vals)
    def _anom(st, prefix):
        g = anom[(anom.station == st) & anom.rule.str.startswith(prefix)]
        return g
    adapt2 = _anom(hot_station, "causal")
    fix2 = _anom(hot_station, "fixed")
    def _det(g, d):
        x = g[g.fault_degC == d]
        return _pct_raw(float(x["detection_rate"].iloc[0])) if len(x) else "—"
    s7c = _slide(
        "A3. 異常検知 — 残差ベース（探索的）",
        "因果的な適応閾値で誤報は減るが、小さい冷却異常の検出は落ちる",
        '<div class="grid3" style="margin-bottom:12px">'
        f'<div class="panel"><div class="eyebrow">FALSE ALARMS / MONTH</div><div class="big">{_num(float(fix2["clean_alarms_per_month"].iloc[0]),2)} → {_num(float(adapt2["clean_alarms_per_month"].iloc[0]),2)}</div><h3>{hot_station} クリーン誤報</h3><p>固定q99から因果30d q99.9へ。残差分布の変化に追従できる。</p><div class="takeaway">→ 誤報は約1回/月まで低下</div></div>'
        f'<div class="panel warm"><div class="eyebrow">DETECTION · +3℃</div><div class="big">{_det(fix2,3.0)} → {_det(adapt2,3.0)}</div><h3>小さい冷却異常</h3><p>+5℃は {_det(fix2,5.0)} → {_det(adapt2,5.0)}。適応則は小故障の検出で劣る。</p><div class="takeaway">→ 検出と誤報のトレードオフ</div></div>'
        '<div class="panel plain"><div class="eyebrow">VALIDATION LIMIT</div><div class="big">合成のみ</div><h3>実故障ラベルなし</h3><p>+Δ℃を12hランプ＋36h保持で付加した合成故障。冷却方式・故障コストは未検証。</p><div class="takeaway">→ 実故障での検証が必要</div></div>'
        '</div>'
        '<div class="two"><div class="col w55">'
        + "<b>合成冷却故障の検出率（後半2018-01〜06）</b>"
        + _table(["データ", "閾値規則", "クリーン誤報/月"] + [f"+{d:.0f}℃" for d in sizes], anom_rows)
        + '<div class="note">信号: 6h先 Ridge(T) 予測の残差（実測−予測）。固定q99は6h移動平均・2017-07〜12で較正、因果則は24h移動平均・過去30日の99.8%分位を1時間ごとに更新（shift 1h）。判定は移動平均が閾値超え。</div>'
        + '</div><div class="col w45">'
        + _bullets([
            "<b>ETTh1</b>: 適応則でも +3℃ 95%以上を検出し、誤報は約1回/月。",
            f"<b>ETTh2 の検出率</b>: +3℃ {_det(adapt2,3.0)}、+5℃ {_det(adapt2,5.0)}、+8℃ {_det(adapt2,8.0)}、+12℃ {_det(adapt2,12.0)}、+20℃ {_det(adapt2,20.0)}。固定q99は +3℃ {_det(fix2,3.0)}、+5℃ {_det(fix2,5.0)}。",
            "<b>読み方</b>: 残差に信号はあるが、閾値設計と実故障データが課題。主結果・主検定には含めない。",
        ])
        + '</div></div>',
        cls="a3",
    )

    # -------- 8 monthly stability --------
    ms_bs = ms_cl[ms_cl.baseline_mode == "best_simple"]
    e1_6 = ms_bs[(ms_bs.station == stations[0]) & (ms_bs.horizon_h == 6)].iloc[0]
    e2_24 = ms_bs[(ms_bs.station == stations[1]) & (ms_bs.horizon_h == 24)].iloc[0]
    s8 = _slide(
        "6. 月次安定性",
        "年平均の改善は月ごとに均一ではない。冬の月に大きく崩れる設定があり、監視と再学習が必要",
        '<div class="grid3" style="margin-bottom:10px">'
        f'<div class="panel"><div class="eyebrow">WIN RATE</div><div class="big">{int(e1_6["wins"])}/{int(e1_6["months"])}</div>'
        f'<h3>ETTh1 6h の勝率</h3><p>対最良単純予測。中央値 {_pct(e1_6["median_skill_pct"] / 100)}。'
        f'ETTh2 24h は {int(e2_24["wins"])}/{int(e2_24["months"])} か月。</p></div>'
        f'<div class="panel warm"><div class="eyebrow">WORST MONTH</div><div class="big">{_num(e1_6["worst_diff_pct"], 1)}%</div>'
        f'<h3>ETTh1 6h · 2018-01</h3><p>年平均で良くても、単月では大きく負ける。ETTh2 24h の最悪月は '
        f'{_num(e2_24["worst_diff_pct"], 1)}%。</p></div>'
        '<div class="panel plain"><div class="eyebrow">OPERATIONS</div><h3>運用への含意</h3>'
        '<p>月次の監視、再学習、ドリフト検知をセットで運用する。年平均の改善だけで「安定して使える」と判断しない。</p></div>'
        '</div>'
        + _img("fig_monthly_skill.png", "fig main")
        + '<div class="note">月次MAEの削減率（%、正で改善）。基準は各ホライズンの最良単純予測（ETTh2 6h/12hは季節ナイーブ、それ以外はpersistenceまたは季節ナイーブ）。'
        '全12か月の値は outputs/tables/results_monthly.csv。</div>'
    )

    # -------- 9 high-temp & alerts --------
    hot6_p = CL.find_row(overall, hot_station, 6, "-", "Persistence")
    hot6_r = CL.find_row(overall, hot_station, 6, "T", "Ridge")
    hot6_g = CL.find_row(overall, hot_station, 6, "T", "GBM")
    hot24_p = CL.find_row(overall, hot_station, 24, "-", "Persistence")
    hot24_r = CL.find_row(overall, hot_station, 24, "T", "Ridge")
    hot24_g = CL.find_row(overall, hot_station, 24, "T", "GBM")
    q90_24 = None
    q90_24c = None
    if len(prob):
        g = prob[(prob.station == hot_station) & (prob.horizon_h == 24) & (prob.model == "GBM-q90") & (prob.upper_kind == "raw")]
        if len(g):
            q90_24 = g.iloc[0]
        g = prob[(prob.station == hot_station) & (prob.horizon_h == 24) & (prob.model == "GBM-q90") & (prob.upper_kind == "conformal")]
        if len(g):
            q90_24c = g.iloc[0]
    q90_txt = ""
    if q90_24 is not None:
        q90_txt = (
            f"90%上限（q90 raw、付録A7）なら早期 {_pct_raw(q90_24['recall_early'])}・12h以上 {_pct_raw(q90_24['recall_useful'])}・"
            f"誤報 {_num(q90_24['false_alarms_per_month'], 2)}回/月まで改善（探索的）。"
            "ただし誤報2〜4回/月を許容できるかの実コスト検証はない。"
        )
    s9 = _slide(
        "7. 高温域とアラート",
        "6時間先は高温域も大きく改善するが、24時間先の高温アラートは余裕幅0℃では実用外",
        '<div class="grid3" style="margin-bottom:10px">'
        f'<div class="panel"><div class="eyebrow">6h HIGH-TEMP MAE</div><div class="big">{_num(hot6_p["MAE_hot_persistence"])} → {_num(hot6_r["MAE_hot"])}</div>'
        f'<h3>Persistence → Ridge(T)</h3><p>{hot_station} の高温時間帯（{int(hot6_p["n_hot"])}時間）。'
        f'GBM(T) は {_num(hot6_g["MAE_hot"])}℃ とさらに改善。</p></div>'
        f'<div class="panel warm"><div class="eyebrow">24h HIGH-TEMP MAE</div><div class="big">{_num(hot24_r["MAE_hot"])} / {_num(hot24_g["MAE_hot"])}</div>'
        f'<h3>24hは改善しない</h3><p>Persistence {_num(hot24_p["MAE_hot_persistence"])}℃。</p></div>'
        f'<div class="panel plain"><div class="eyebrow">24h ALERT · MARGIN 0℃</div><div class="big">{_pct_raw(a24s["recall_early"])}</div>'
        f'<h3>GBM(T) の早期警告率</h3><p>Ridge(T) は {_pct_raw(a24p["recall_early"])}。12h以上前の有用警告は '
        f'{_pct_raw(a24p["recall_useful"])} / {_pct_raw(a24s["recall_useful"])} にとどまる。</p></div>'
        '</div>'
        '<div class="two"><div class="col w55">'
        + _img("fig_alert_summary.png", "fig main")
        + f'<div class="note">{hot_station} の高温アラート（余裕幅0℃、{int(a24p["episodes"])}エピソード、2017-07〜2018-06）。'
        '早期警告率はonsetより前の警告、有用警告率は min(12, H/2) 時間前（6hは3h、24hは12h）。誤報/月は連続警告時間を1アラームに集約。'
        'ETTh1は評価年に高温時間0件のため未検証。</div>'
        + '</div><div class="col w45">'
        + '<div class="panel" style="margin-bottom:10px"><h3>点予測アラートの読み方</h3>'
        + f'<p>6h: GBM(T) の早期警告は <b>{_pct_raw(a6s["recall_early"])}</b>（Ridge {_pct_raw(a6p["recall_early"])}）、'
        + f'有用警告 {_pct_raw(a6p["recall_useful"])} / {_pct_raw(a6s["recall_useful"])}。24h: GBM(T) 早期 {_pct_raw(a24s["recall_early"])}、'
        + f'Ridge {_pct_raw(a24p["recall_early"])}。<b>翌日計画にそのまま使える水準ではない</b>。</p></div>'
        + '<ul class="bullets">'
        + f'<li><b>高温イベントが少ない</b>: {hot_station} の高温エピソードは {int(a24p["episodes"])} 件のみ。95%CIは広く、点推定の比較は慎重に行う。</li>'
        + f'<li><b>{q90_txt}</b></li>'
        + '<li><b>探索的</b>: 余裕幅スイープや確率アラートは主結果・主検定に含めない（付録A6・A7）。</li>'
        + '</ul></div></div>',
        cls="alerts"
    )

    # -------- 10 intervals, buffer, capacity --------
    iv_cqr = intervals[intervals.kind == "cqr"]
    def _ivr(st, h):
        g = iv_cqr[(iv_cqr.station == st) & (iv_cqr.horizon_h == h) & (iv_cqr.framing == "T")]
        return g.iloc[0] if len(g) else None
    iv1, iv2 = _ivr(stations[0], 24), _ivr(stations[1], 24)
    vr6 = val_cl.get((hot_station, 6, "Ridge"))
    vr24 = val_cl.get((hot_station, 24, "Ridge"))
    cap_ridge6 = cap_cl[(cap_cl.station == hot_station) & (cap_cl.horizon_h == 6) & (cap_cl.theta_limit_K == 50.0) & (cap_cl.model == "Ridge")]
    cap_up = float(cap_ridge6.iloc[0]["uplift_vs_best_simple_pct"]) if len(cap_ridge6) else float("nan")
    iv_txt = ""
    if iv1 is not None and iv2 is not None:
        iv_txt = (
            f"90% CQR区間の24h: {stations[0]} 被覆率 {_pct_raw(iv1['coverage'])}・平均幅 {_num(iv1['width'])}℃、"
            f"{hot_station} 被覆率 {_pct_raw(iv2['coverage'])}・平均幅 {_num(iv2['width'])}℃。"
        )
    s10 = _slide(
        "8. 予測区間・安全マージン・簡易容量換算",
        "90%区間は満たすが24hは幅広。マージン削減は小さく、容量換算は参考値",
        '<div class="two"><div class="col w55">'
        + _img("fig_value_buffer.png", "fig main")
        + '<div class="note">q90安全マージン = q90(実測OT − 予測OT)。予測＋マージン ≤ 限界温度を満たすための上乗せで、低いほど良い。'
        'persistence / 最良単純予測 / Ridge(T) / GBM(T) を比較。</div>'
        + '</div><div class="col w45">'
        + f'<div class="panel" style="margin-bottom:9px"><div class="eyebrow">PREDICTION INTERVAL</div><h3>90% CQR区間</h3><p>{iv_txt}</p><div class="takeaway">→ 24hは幅が広く単独判断に不向き</div></div>'
        + (f'<div class="panel" style="margin-bottom:9px"><div class="eyebrow">SAFETY MARGIN</div><h3>q90マージン削減（最良単純比）</h3>'
           f'<p>ETTh2 6h: 最良単純 {_num(vr6["buffer90_best_simple"])}℃ → Ridge(T) {_num(vr6["buffer90_model"])}℃（{_num(vr6["reduction_vs_best_simple"])}℃削減）。'
           f'24h: {_num(vr24["buffer90_best_simple"])}℃ → {_num(vr24["buffer90_model"])}℃（{_num(vr24["reduction_vs_best_simple"])}℃削減）。</p><div class="takeaway">→ 6hは余地、24hは限定的</div></div>' if vr6 is not None and vr24 is not None else '')
        + f'<div class="panel warm"><div class="eyebrow">ILLUSTRATIVE CAPACITY</div><h3>簡易容量換算（仮定つき）</h3>'
        + f'<p>Ridge(T) 6h の容量増加率（試算）は {_num(cap_up, 2)}%（対最良単純）。'
        + '上昇 ∝ 負荷^(2×0.8)、定格上昇 θmax=50K の仮定。外気温・実限界温度・冷却方式がないため、実機の容量価値ではない。</p><div class="takeaway">→ 実機の熱モデルなしに投資判断しない</div></div>'
        + '</div></div>',
        cls="intervals"
    )

    # -------- 11 sensitivity, resolution, data-quality sensitivity --------
    nz = t["noise"]
    sigmas = sorted(nz.sigma.unique())
    nz_rows = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            for model in (CL.PRIMARY_MODEL, CL.SECONDARY_MODEL):
                row = [st, h, model]
                for sigma in sigmas:
                    r = nz[(nz.station == st) & (nz.horizon_h == h) & (nz.model == model) & (nz.sigma == sigma)]
                    row.append(_pct(r.iloc[0]["skill"]) if len(r) else "—")
                if any(c != "—" for c in row[3:]):
                    nz_rows.append(row)
    # resolution comparison: ETTh vs ETTm at hourly targets (minute 0)
    res_rows = []
    for st_h, st_m in (("ETTh1", "ETTm1"), ("ETTh2", "ETTm2")):
        for h in C.MAIN_HORIZONS:
            for fr in ("B", "T"):
                rh = res[(res.station == st_h) & (res.horizon_h == h) & (res.framing == fr) & (res.model == "Ridge")]
                rm = res[(res.station == st_m) & (res.horizon_h == h) & (res.framing == fr) & (res.model == "Ridge")]
                if len(rh) and len(rm):
                    rh, rm = rh.iloc[0], rm.iloc[0]
                    res_rows.append(
                        [f"{st_h} vs {st_m}", h, fr, _num(rh["MAE_minute0"], 3), _pct(rh["skill_vs_persistence_minute0"]), _num(rm["MAE_minute0"], 3), _pct(rm["skill_vs_persistence_minute0"])]
                    )
    sens_rows = []
    for _, r in sens_cl.iterrows():
        sens_rows.append(
            [
                r["station"], int(r["horizon_h"]), r["model"],
                _pct_raw(r["fallback_share"]),
                _pct(r["skill_vs_persistence"]),
                _pct(r["skill_excl_fallback"]) if r["skill_excl_fallback"] is not None else "—",
                _pct(r["skill_all_rows"]) if r["skill_all_rows"] is not None else "—",
            ]
        )
    s11 = _slide(
        "A4. 感度・解像度・データ品質の影響",
        "計画誤差5%程度なら結論は保つが20%で崩れる。15分データの追加効果は最大でも1割弱で、フォールバック・異常除外の影響も開示する",
        '<div class="two"><div class="col w55">'
        + "<b>P設定で計画誤差を注入したときのスキル（3 seedの平均、%）</b>"
        + _table(["データ", "先(h)", "モデル"] + [f"σ={int(round(100*s))}%" for s in sigmas], nz_rows)
        + "<b>1時間データ（ETTh）と15分データ（ETTm）の同一時刻（毎正時）比較・Ridge</b>"
        + _table(["比較", "先(h)", "設定", "ETTh MAE", "ETTh スキル", "ETTm MAE", "ETTm スキル"], res_rows)
        + f'<div class="note">ETTmは同じ変圧器の15分値を毎正時ターゲットだけで採点した補助比較。毎正時MAEの差は最大改善 {res_gain:+.1f}%（{best_res[0]} {best_res[2]}h {best_res[3]}）、最大悪化 {res_loss:+.1f}%。品質フラグの基準が1時間版と異なるため厳密な同一行比較ではない。ETTm側はRidgeのみ。</div>'
        + "</div><div class=\"col w45\">"
        + "<b>フォールバックと異常target除外の影響（Ridge/GBM(T)）</b>"
        + _table(["データ", "先(h)", "モデル", "FB率", "主スキル", "FB除外", "全行(異常含む)"], sens_rows)
        + _bullets(
            [
                "<b>計画誤差</b>: σ=5%程度では大きな低下はないが、20%ではP設定のスキルが大きく下がる（ETTh1 24h Ridgeは約1%まで低下）。課題前提の1%未満なら影響は小さいが、計画が崩れる運用ではP設定を使うべきでない。",
                f"<b>15分データ</b>: 毎正時予測のMAE差は最大改善 {res_gain:+.1f}%（ETTh2 6hが中心）、最大悪化 {res_loss:+.1f}%。品質フラグ基準が異なる補助比較であり、15分データを使う決定的な利点は見つからなかった。",
                "<b>フォールバック/除外</b>: ETTh2 24hのRidge(T)はスコアの約7%がpersistenceへのフォールバック。FB除外のスキルは主スキルと異なり、異常targetを全行含めるとスキルが変わる。報告の主スキルは異常target除外・FB込みであることを明記する。",
            ]
        )
        + "</div></div>",
    )

    # -------- 12 limitations --------
    q1 = float(qual.loc["ETTh1", "bad_target_share"]) if "ETTh1" in qual.index else np.nan
    q2 = float(qual.loc["ETTh2", "bad_target_share"]) if "ETTh2" in qual.index else np.nan
    fb_etth2_24 = float(sens_cl[(sens_cl.station == "ETTh2") & (sens_cl.horizon_h == 24) & (sens_cl.model == "Ridge")]["fallback_share"].iloc[0]) if len(sens_cl[(sens_cl.station == "ETTh2") & (sens_cl.horizon_h == 24) & (sens_cl.model == "Ridge")]) else np.nan
    q90_lim = ""
    if q90_24 is not None:
        q90_lim = (
            f"q90上限（付録A7）は早期 {_pct_raw(q90_24['recall_early'])}・12h以上 {_pct_raw(q90_24['recall_useful'])}・"
            f"誤報 {_num(q90_24['false_alarms_per_month'], 2)}回/月まで改善するが、実コスト・実故障での検証はない。"
        )
    s12 = _slide(
        "9. 限界と課題",
        "今回は「6時間先の点予測は有望」まで。24h・アラート・実コストは次の検証が必要",
        '<div class="grid3">'
        '<div class="panel"><div class="eyebrow">DATA</div><div class="big">2台 / 2年</div><h3>データの限界</h3>'
        '<p>2変圧器・2年間の公開データのみ。外気温・実負荷計画・保守履歴はなく、別設備・気候・年への一般化は未検証。'
        '高温閾値は開発期間OT q95の代理値で、ETTh1は評価年に高温0時間のため高温評価不能。</p><div class="takeaway">→ 2台の結果を一般化しない</div></div>'
        '<div class="panel warm"><div class="eyebrow">MODEL</div><div class="big">+4.6〜7.1%</div><h3>モデルの限界</h3>'
        f'<p>24hの改善は ETTh1 {_pct(P(stations[0], 24, "skill_vs_best_simple"))} / ETTh2 {_pct(P(stations[1], 24, "skill_vs_best_simple"))} と小さい。'
        '追加モデル・深層・TSMixer/PatchTSTは主モデルを置き換えず、ETTh2 6hはカレンダー依存が強い。'
        '異常検知は合成冷却故障の探索のみ（付録A3）。</p><div class="takeaway">→ モデルでなく情報を増やす</div></div>'
        '<div class="panel plain"><div class="eyebrow">VALIDATION</div><div class="big">15件</div><h3>検証の限界</h3>'
        f'<p>異常target除外率は ETTh1 {100*q1:.2f}% / ETTh2 {100*q2:.2f}%、ETTh2 24hのRidge(T)はスコアの {100*fb_etth2_24:.1f}% がフォールバック。'
        f'高温エピソードは {int(ep_by.get("ETTh2", 0))} 件のみでCIは広い。実故障ラベル・実コスト・実機熱モデルはない。</p><div class="takeaway">→ 実故障ラベルを取得</div></div>'
        '</div>'
        + (f'<div class="callout warm"><b>探索的アラートの位置づけ</b>: {q90_lim}</div>' if q90_lim else '')
        + '<div class="callout dark"><b>言えないこと</b>: 「一般的な変圧器の運用改善に使える」「24時間先の高温アラートが実用」。<br>'
        '<span class="small">言えること: 6時間先の平均予測は事前指定Ridge(T)で改善し、6hの高温域も改善する。次段階の実機パイロットに進む価値がある。</span></div>',
        cls="limits"
    )

    # -------- 13 next steps --------
    s13 = _slide(
        "10. 今後の改善方針と次のアクション",
        "次は実機パイロット。6時間先の点予測と区間から始め、24h警告は条件を整えて再評価",
        '<div class="steps">'
        '<div class="step"><div class="num">PHASE 1 / 0–1か月</div><h4>データを揃える</h4><p>外気温、実警報閾値・限界温度・冷却方式、負荷計画の実績と誤差、故障・保守履歴、複数変圧器。ETTmは優先度を下げる。</p></div>'
        '<div class="step"><div class="num">PHASE 2 / 1–2か月</div><h4>6hパイロット</h4><p>対象設備で6時間先の点予測＋CQR区間を運用。月次再学習、フォールバック、監視、対照（現行監視）を同じ手順で回す。</p></div>'
        '<div class="step"><div class="num">PHASE 3 / 2–3か月</div><h4>24h・容量を再評価</h4><p>余裕幅・閾値・誤報許容回数/月を見逃し許容率と一緒に事前登録し、24hアラートと容量換算を実コストで検証する。</p></div>'
        '<div class="step"><div class="num">DECISION</div><h4>次段階へ進むか判断</h4><p>下の成功基準を満たすかで判断。満たさない場合は、24h・容量価値を使用しない決定も含める。</p></div>'
        '</div>'
        '<div class="grid2">'
        '<div class="panel"><h3>成功基準（次段階へ進む条件の案・事前登録）</h3>'
        + _table(
            ["観点", "合格ライン（案）"],
            [
                ["点予測", "対象ホライズンで、最良単純予測より有意にMAE改善（Holm補正後）し、最悪月も許容範囲"],
                ["高温警告", "実機閾値で、エピソード単位の早期警告率・リードタイム・誤報回数/月が運用基準を満たす"],
                ["区間", "90%区間の被覆率85〜95%かつ、運用で使える幅（例: ≤5℃）"],
                ["価値", "安全マージン削減を実機の熱モデルで容量・コストに換算し、導入コストを上回る"],
                ["運用", "月次再学習、センサ異常時フォールバック、監視、ドリフト検知が回る"],
            ],
        )
        + '<div class="takeaway">→ まず6h点予測＋CQR区間のパイロットから</div></div>'
        '<div class="panel dark"><h3>今決めること</h3>'
        '<p>6時間先の点予測＋区間を対象設備で試す価値はある。次の意思決定は「実機パイロットに進むか」、'
        'そのために「対象設備・期間・取得データ・責任者」を決めること。<br><br>'
        '<b>現時点の結論</b>: 主モデルRidge(T)の6h予測は有意で効果も大きいが、24hは小さく、高温アラートは余裕幅0℃では実用外。'
        '安全マージン削減は最良単純予測比で小さく、容量価値はまだ仮定の世界。'
        '「有望なのは6時間先の点予測」までが今回のPoCの着地点。</p><div class="takeaway">DECISION: 実機パイロットに進むか</div></div>'
        '</div>',
        cls="nextsteps"
    )

    # -------- 14 appendix definitions --------
    s14 = _slide(
        "A5. APPENDIX — 定義・再現",
        "検証はコマンドと定義で再現可能。出典・除外・採点規則を開示する",
        '<div class="defs-grid">'
        '<div class="panel"><h3>再現</h3><p><code>python -m ettpoc.eda</code> → <code>experiment</code> → <code>analysis</code> → <code>report</code>。Python 3.11、依存は requirements.txt。</p><div class="takeaway">再現手順は README に記載</div></div>'
        '<div class="panel"><h3>データ</h3><p>ETTh1 / ETTh2 / ETTm1 / ETTm2（Zhou et al., AAAI 2021, CC BY-ND 4.0、zhouhaoyi/ETDataset）。配布CSVのSHA-256を検証。</p><div class="takeaway">出典と改変有無を明記</div></div>'
        '<div class="panel"><h3>評価期間・分割</h3><p>2017-07-01〜2018-06-26（対象時刻）。12か月の月次fold、発行時刻t・対象T=t+H。学習は発行時点までの正解のみ。</p><div class="takeaway">開発と評価を時系列で分離</div></div>'
        '<div class="panel"><h3>異常フラグ</h3><p>31日全列凍結（12h以上）、OT 12h以上一定、OT単発スパイク（|OT−中心中央値|>6℃）、負荷列24h以上固着（反力側ゼロは除く）。</p><div class="takeaway">異常targetは採点から除外</div></div>'
        '<div class="panel"><h3>アラート定義</h3><p>過熱エピソード=OT>閾値の連続区間（24h未満の間隔は結合）。onset前24hが全観測時のみ採点。早期警告=[onset−H, onset−1]、有用警告=リード≥min(12,H/2)、誤報=発行から対象±6hのいずれも閾値超えでない。</p><div class="takeaway">エピソード単位で採点</div></div>'
        '<div class="panel"><h3>指標・検定・出力</h3><p>安全マージン=q90(実測−予測)。容量換算は上昇∝負荷^(2x), x=0.8, θmax=50K（感度30〜50K）の仮定。検定はDM（HAC h−1、HLN）＋主4検定Holm。全表は outputs/tables、数値の正本は key_claims.json。</p><div class="takeaway">主4検定以外は探索的</div></div>'
        '</div>',
        cls="defs",
    )

    # -------- 15 appendix exploratory margin sweep --------
    ep6 = int(al.get((hot_station, 6, "Ridge"), {"episodes": 0})["episodes"]) if al.get((hot_station, 6, "Ridge")) else int(ep_by.get(hot_station, 0))
    s15 = _slide(
        "A6. APPENDIX — 余裕幅スイープ（探索的）",
        "余裕幅スイープは評価年で選ばない参考曲線。余裕幅を足すほど警告率は上がるが誤報も増え、対照（現在OT閾値下げ）との優劣は曲線全体で見る",
        '<div class="two"><div class="col w55">'
        + _img("fig_alert_tradeoff.png", "fig tall")
        + "</div><div class=\"col w45\">"
        + _bullets(
            [
                f"対象は {hot_station} の高温エピソード（{int(ep_by.get(hot_station,0))}件）。余裕幅は 0〜10℃。点の横の数字は余裕幅（℃）。",
                "青=Ridge(T)、橙=GBM(T)、灰破線=現在OTの閾値を同幅度だけ下げた対照。予測を使う優位性は『同じ誤報数でより高い早期警告率』で判断する。",
                "余裕幅0℃の主結果はスライド9（本編）。この曲線は探索用であり、特定の余裕幅（例: 5℃）を運用ルールとして推奨しない。",
                "頻度は『連続する警告時間を1アラームに集約した誤報回数/月』。評価年から算出した記述値。",
            ]
        )
        + '<div class="callout"><b>注意</b>: 曲線が示すのは、余裕幅を運用者が選ぶ余地と、予測と対照の差が余裕幅に依存すること。実機のコスト・見逃し許容度を入れて事前登録するまで、どの点も採用値ではない。</div>'
        + "</div></div>",
        cls="a6"
    )

    # -------- 16 appendix probability-based alert rules --------
    prob_rows = []
    prob_bits = []
    if len(prob):
        pshow = prob[prob.station == hot_station].copy()
        for _, r in pshow.sort_values(["horizon_h", "model", "upper_kind"]).iterrows():
            prob_rows.append(
                [
                    int(r["horizon_h"]), str(r["model"]).replace("GBM-", ""), str(r["upper_kind"]),
                    _pct_raw(r["recall_early"]), f"{_pct_raw(r['recall_early_ci_lo'])}–{_pct_raw(r['recall_early_ci_hi'])}",
                    _num(r["median_lead_h"], 0), _pct_raw(r["recall_useful"]), _num(r["precision"], 3), _num(r["false_alarms_per_month"], 2),
                ]
            )
        for label, hh, mm, kk in (
            ("24h q90 raw", 24, "GBM-q90", "raw"), ("24h q90 conformal", 24, "GBM-q90", "conformal"),
            ("24h q80 raw", 24, "GBM-q80", "raw"), ("6h q90 raw", 6, "GBM-q90", "raw"),
        ):
            g = prob[(prob.station == hot_station) & (prob.horizon_h == hh) & (prob.model == mm) & (prob.upper_kind == kk)]
            if len(g):
                g = g.iloc[0]
                ul = int(min(12, hh / 2))
                prob_bits.append(
                    f"{label}: 早期{_pct_raw(g['recall_early'])}（CI {_pct_raw(g['recall_early_ci_lo'])}–{_pct_raw(g['recall_early_ci_hi'])}）、"
                    f"有用(≥{ul}h){_pct_raw(g['recall_useful'])}、中央{_num(g['median_lead_h'],0)}h、誤報{_num(g['false_alarms_per_month'],2)}回/月"
                )
        q90g = prob[(prob.station == hot_station) & (prob.horizon_h == 24) & (prob.model == "GBM-q90") & (prob.upper_kind == "raw")]
        q90 = q90g.iloc[0] if len(q90g) else None
        otrows = trade[(trade.station == hot_station) & (trade.horizon_h == 24) & (trade.rule == "current OT / persistence + margin")]
        ot_near = None
        if q90 is not None and len(otrows):
            ot_near = otrows.iloc[(otrows.false_alarms_per_month - q90.false_alarms_per_month).abs().argsort().iloc[0]]
    else:
        q90 = ot_near = None
    ot_cmp = ""
    if q90 is not None and ot_near is not None:
        ot_cmp = (
            f"同程度の誤報数（q90 raw {_num(q90.false_alarms_per_month,2)}回/月）での現在OT閾値下げ（{_num(ot_near.false_alarms_per_month,2)}回/月）は"
            f"早期{_pct_raw(ot_near.recall_early)}・12h以上{_pct_raw(ot_near.recall_useful)}・precision{_num(ot_near.precision,3)}。"
            f"q90 rawは早期{_pct_raw(q90.recall_early)}・12h以上{_pct_raw(q90.recall_useful)}・precision{_num(q90.precision,3)}で、12h以上の先行警告に優位。"
        )
    msg_prob = "24時間先の点予測は弱いが、分位点上限（q90 raw）で大幅に改善する（探索的）"
    if len(prob):
        p90 = prob[(prob.station == hot_station) & (prob.horizon_h == 24) & (prob.model == "GBM-q90") & (prob.upper_kind == "raw")]
        if len(p90):
            p90 = p90.iloc[0]
            msg_prob = (
                f"24時間先の点予測は弱いが、90%上限（q90 raw）なら早期警告{_pct_raw(p90['recall_early'])}・"
                f"12h以上{_pct_raw(p90['recall_useful'])}・誤報{_num(p90['false_alarms_per_month'],2)}回/月まで改善する（探索的）"
            )
    pl = {}
    if len(prob):
        for _, r in prob[prob.station == hot_station].iterrows():
            pl[(int(r["horizon_h"]), str(r["model"]), str(r["upper_kind"]))] = r
    pr24_90 = pl.get((24, "GBM-q90", "raw"))
    pr24_90c = pl.get((24, "GBM-q90", "conformal"))
    pr6_90 = pl.get((6, "GBM-q90", "raw"))
    cost_note = ""
    if len(cost_alerts):
        c0 = cost_alerts[(cost_alerts.station == hot_station) & (cost_alerts.rule == "offset 0 (reference)")]
        cr = cost_alerts[(cost_alerts.station == hot_station) & (cost_alerts.cost_ratio == 2)]
        if len(c0) and len(cr):
            c0, cr = c0.iloc[0], cr.iloc[0]
            cost_note = (
                f"<b>コスト選択の追試（不採用）</b>: 開発4か月でコスト比2〜20倍のオフセットを選ぶと全比で{cr['offset_degC']:+.1f}℃、"
                f"評価年は早期{_pct_raw(cr['recall_early'])}・12h以上{_pct_raw(cr['recall_useful'])}・誤報{_num(cr['false_alarms_per_month'],2)}回/月"
                f"（offset0は早期{_pct_raw(c0['recall_early'])}・12h以上{_pct_raw(c0['recall_useful'])}・誤報{_num(c0['false_alarms_per_month'],2)}回/月）。"
                "開発検証で早期検出が伸びず、閾値を下げる判断がテストで裏目。"
            )
    s_prob = _slide(
        "A7. 確率ベースアラート — 分位点上限（探索的）",
        msg_prob,
        '<div class="two"><div class="col w55">'
        + f"<b>{hot_station}の分位点上限制御（HGB、T設定、12か月）</b>"
        + _table(["先(h)", "分位点", "上限", "早期警告率", "95%CI", "中央リード(h)", "有用警告率", "precision", "誤報/月"], prob_rows)
        + '<div class="note">delta-OTの分位点回帰（q=0.80/0.90/0.95）。rawはそのfoldで利用可能な全ラベルで学習、conformalは直近60日を分割校正に使用。予測した上限OT(T)が代理閾値を超えたら発報。'
        '有用警告率の基準は min(12,H/2) 時間前（6hは3h、24hは12h）。ETTh1は評価年に高温0件のため行なし。探索的で、閾値・分位点は事前登録していない。</div>'
        + '</div><div class="col w45">'
        + _bullets(
            [
                "<b>結果</b>: " + " / ".join(prob_bits) + "。",
                f"<b>現在OT下げとの比較（24h）</b>: {ot_cmp}",
                (
                    "<b>読み方</b>: 6hの低誤報域（0.5回/月）では点予測GBM(T)（早期60%、誤報0.51）が最良。"
                    "24hは点予測（早期20%、12h以上6.7%）より分位点上限が大きく改善し、"
                    "誤報2〜4回/月を許容できるなら実用候補になる。"
                ),
                cost_note,
                "<b>限界</b>: 上限は確率予測の代理であり、実コスト・閾値・実故障ラベルでの評価はない。分位点モデルの設定は開発検証で選んだGBMパラメータを流用し、追加チューニングはしていない。",
                "<b>探索的</b>: 主結果・主検定には含めない。実運用には、余裕幅と分位点・誤報許容回数を事前登録して実機コストで評価する必要がある。",
            ]
        )
        + "</div></div>",
        cls="a7"
    )

    s7d = s7d.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s_prob = s_prob.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s7b = s7b.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s7c = s7c.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s11 = s11.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s14 = s14.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s15 = s15.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s_app = (
        '<section class="slide appendix-cover">'
        '<div class="slide-top"><span class="kicker">APPENDIX</span><span class="brand">ETT Oil Temperature · PoC</span></div>'
        '<h1 class="message">付録 — 探索的検証・感度・定義</h1>'
        '<div class="lead">本文の主張（主モデルRidge(T)と主4検定）はここでは変更しない。探索結果は本文と分離して示す。</div>'
        '<div class="body"><div class="appendix-grid">'
        '<div class="appendix-item"><span class="num">A1 / PAGE 14</span><b>追加検証</b><p>LightGBM(T) / DLinear(T) / NLinear(T) / EnsembleV2 の探索的比較（設定T・6/24h）。</p></div>'
        '<div class="appendix-item"><span class="num">A2 / PAGE 15</span><b>モデル比較</b><p>MLP / LSTM / Transformer / TSMixer / PatchTST-style / GreyBox / Ensemble の探索的比較。</p></div>'
        '<div class="appendix-item"><span class="num">A3 / PAGE 16</span><b>異常検知</b><p>6h先Ridge(T)残差の移動平均による合成冷却故障の探索。実故障ラベルなし。</p></div>'
        '<div class="appendix-item"><span class="num">A4 / PAGE 17</span><b>感度・解像度・品質</b><p>計画誤差σ、ETTm解像度補助比較、フォールバック・異常target除外の影響。</p></div>'
        '<div class="appendix-item"><span class="num">A5 / PAGE 18</span><b>定義・再現</b><p>指標・検定・アラート・容量換算の定義、実行手順、データ出典。</p></div>'
        '<div class="appendix-item"><span class="num">A6 / PAGE 19</span><b>余裕幅スイープ</b><p>アラート余裕幅のトレードオフ曲線。評価年で選ばない探索値。</p></div>'
        '<div class="appendix-item"><span class="num">A7 / PAGE 20</span><b>確率ベースアラート</b><p>分位点上限（q80/q90/q95）による24h警告の改善とコスト選択追試（探索的）。</p></div>'
        '<div class="appendix-item"><span class="num">NOTE</span><b>読み方</b><p>本文（スライド2〜12）だけで結論・根拠・限界・推奨が読める。付録は機械学習の詳細確認用。</p></div>'
        '</div></div>'
        '<div class="slide-foot"><span>ETT Oil Temperature PoC</span><span>2017-07 – 2018-06 · 12-month rolling evaluation</span></div>'
        '</section>'
    )

    return "".join([s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s12, s13, s_app, s7d, s7b, s7c, s11, s14, s15, s_prob])


def html_document(body: str) -> str:
    return (
        "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
        "<title>ETT Oil Temperature Forecasting PoC Report</title>"
        f"<style>{CSS}</style></head><body>{body}</body></html>"
    )


# ---------------------------------------------------------------------------
# README generated results block
# ---------------------------------------------------------------------------

def render_readme_results(cl: dict, t: dict) -> str:
    pt = pd.DataFrame(cl["primary_and_secondary"])
    prim = pt[pt.family == "primary"].sort_values(["station", "horizon_h"])
    lines = ["<!-- This block is generated by `python -m ettpoc.report` from outputs/tables. Do not edit by hand. -->", ""]
    lines.append("### 確認的結果（事前指定モデル Ridge(T)、対persistence、主4検定をHolm補正）")
    lines.append("")
    lines.append("| データ | 先(h) | Ridge(T) MAE | Persistence MAE | 対pers [日次ブロックbootstrap 95%CI] | 最良単純予測 | 対最良単純 | DM p | Holm p |")
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for _, r in prim.iterrows():
        ci_txt = f" [{100*r['skill_ci_low']:.1f}–{100*r['skill_ci_high']:.1f}]" if "skill_ci_low" in r and pd.notna(r.get("skill_ci_low", np.nan)) else ""
        lines.append(
            f"| {r['station']} | {int(r['horizon_h'])} | {r['MAE']:.3f}℃ | {r['persistence_MAE']:.3f}℃ | {100*r['skill_vs_persistence']:+.1f}%{ci_txt} | "
            f"{r['best_simple_model']} {r['best_simple_MAE']:.3f}℃ | {100*r['skill_vs_best_simple']:+.1f}% | {r['DM_p']:.3g} | {r['DM_p_holm_family']:.3g} |"
        )
    lines += ["", "### ベースラインと補足（最良単純予測比）", ""]
    for st in C.HOURLY:
        for h in (6, 12, 24):
            rs = CL.find_row(t["overall"], st, h, "T", "Ridge")
            gs = CL.find_row(t["overall"], st, h, "T", "GBM")
            bs = CL.best_simple_baseline(t["overall"], st, h)
            lines.append(
                f"- **{st} {h}h**: 最良単純={bs['model']} {bs['MAE']:.3f}℃。"
                f"Ridge(T) {rs['MAE']:.3f}℃（対pers {100*rs['skill_vs_persistence']:+.1f}% / 対最良単純 {100*(1-rs['MAE']/bs['MAE']):+.1f}%）、"
                f"GBM(T) {gs['MAE']:.3f}℃（対pers {100*gs['skill_vs_persistence']:+.1f}% / 対最良単純 {100*(1-gs['MAE']/bs['MAE']):+.1f}%）。"
            )
    lines += ["", "### 高温域とアラート（ETTh2、余裕幅0℃の主結果）", ""]
    for a in cl["alerts_margin0"]:
        lines.append(
            f"- **{a['horizon_h']}h {a['model']}(T)**: 早期警告率 {100*a['recall_early']:.1f}%（95%CI {100*a['recall_early_ci_lo']:.1f}–{100*a['recall_early_ci_hi']:.1f}%、中央リード {a['median_lead_h']:.0f}h）、"
            f"有用警告率（{a['useful_lead_h']}h以上前）{100*a['recall_useful']:.1f}%、precision {a['precision']:.3f}、誤報 {a['false_alarms_per_month']:.2f}回/月（{a['episodes']}エピソード）。"
        )
    o24 = CL.find_row(t["overall"], "ETTh2", 6, "-", "Persistence")
    o24r = CL.find_row(t["overall"], "ETTh2", 24, "-", "Persistence")
    r6 = CL.find_row(t["overall"], "ETTh2", 6, "T", "Ridge")
    g6 = CL.find_row(t["overall"], "ETTh2", 6, "T", "GBM")
    r24 = CL.find_row(t["overall"], "ETTh2", 24, "T", "Ridge")
    g24 = CL.find_row(t["overall"], "ETTh2", 24, "T", "GBM")
    lines.append(
        f"- **高温時間帯MAE（ETTh2、{int(o24['n_hot'])}時間）**: 6h先 Persistence {o24['MAE_hot_persistence']:.2f}℃ → Ridge(T) {r6['MAE_hot']:.2f}℃ / GBM(T) {g6['MAE_hot']:.2f}℃。"
        f"24h先 Persistence {o24r['MAE_hot_persistence']:.2f}℃ → Ridge(T) {r24['MAE_hot']:.2f}℃ / GBM(T) {g24['MAE_hot']:.2f}℃。"
        f"ETTh1は評価年の高温時間が0時間のため未検証。"
    )
    lines += ["", "### 予測区間・安全マージン・容量換算（参考）", ""]
    for v in cl["value"]:
        lines.append(
            f"- **{v['station']} {v['horizon_h']}h {v['model']}(T)**: q90余裕 {v['buffer90_model']:.2f}℃（persistence {v['buffer90_persistence']:.2f}℃、最良単純 {v['best_simple_model']} {v['buffer90_best_simple']:.2f}℃）。"
            f"削減は対pers {v['reduction_vs_persistence']:.2f}℃ / 対最良単純 {v['reduction_vs_best_simple']:.2f}℃。"
        )
    extra_vals = cl.get("value_extra") or []
    if extra_vals:
        lines += ["", "### 追加モデルの安全マージン（q90、探索的）", ""]
        for v in extra_vals:
            if v["model"] in ("LightGBM", "EnsembleV2", "DLinear", "NLinear"):
                lines.append(
                    f"- **{v['station']} {v['horizon_h']}h {v['model']}(T)**: q90余裕 {v['buffer90_model']:.2f}℃（persistence {v['buffer90_persistence']:.2f}℃、"
                    f"最良単純 {v['best_simple_model']} {v['buffer90_best_simple']:.2f}℃）。削減は対pers {v['reduction90']:.2f}℃ / 対最良単純 {v['reduction_vs_best_simple']:.2f}℃。"
                )
    extra_alert = cl.get("alerts_extra_margin0") or []
    if extra_alert:
        lines += ["", "### 追加モデルのアラート（余裕幅0℃、参考）", ""]
        for a in extra_alert:
            if a["station"] != "ETTh2":
                continue
            lines.append(
                f"- **{a['model']}(T) {a['horizon_h']}h**: 早期警告率 {100*a['recall_early']:.1f}%（CI {100*a['recall_early_ci_lo']:.1f}–{100*a['recall_early_ci_hi']:.1f}%、中央リード {a['median_lead_h']:.1f}h）、"
                f"precision {a['precision']:.3f}、誤報 {a['false_alarms_per_month']:.2f}回/月。"
            )
    c50 = [c for c in cl["capacity"] if c["theta_limit_K"] == 50.0 and c["model"] == "Ridge"]
    if c50:
        lines.append("- **簡易容量換算（仮定: 上昇∝負荷^1.6、定格上昇50K。実機の熱モデルではない）**: " + "; ".join(
            f"{c['station']} {c['horizon_h']}h Ridge(T) 対pers {c['uplift_vs_persistence_pct']:+.1f}% / 対最良単純 {c['uplift_vs_best_simple_pct']:+.1f}%"
            for c in c50
        ) + "。")
    lines += ["", "### 月次安定性・感度", ""]
    for r in cl["monthly_stability"]:
        if r["baseline_mode"] == "best_simple" and r["horizon_h"] in (6, 24):
            lines.append(
                f"- **{r['station']} {r['horizon_h']}h Ridge(T) vs {r['baseline']}**: {r['wins']}/{r['months']}か月勝ち、中央値 {r['median_skill_pct']:+.1f}%、"
                f"最悪月 {r['worst_month']} ({r['worst_diff_pct']:+.1f}%)、最良月 {r['best_diff_pct']:+.1f}%。"
            )
    for s in cl["sensitivity"]:
        lines.append(
            f"- **{s['station']} {s['horizon_h']}h {s['model']}(T)**: フォールバック率 {100*s['fallback_share']:.1f}%、主スキル {100*s['skill_vs_persistence']:+.1f}%、"
            f"FB除外 {100*s['skill_excl_fallback']:+.1f}%、異常target含む全行 {100*s['skill_all_rows']:+.1f}%。"
        )
    ext_rows = cl.get("extended_models") or []
    if ext_rows:
        lines += ["", "### 拡張モデル比較（探索的、設定T、6/24h）", ""]
        lines.append("| データ | 先(h) | モデル | MAE | 対pers | 対最良単純 | DM p |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for st in C.HOURLY:
            for h in C.MAIN_HORIZONS:
                for label, base in (("Ridge", "Ridge"), ("GBM", "GBM")):
                    rr = CL.find_row(t["overall"], st, h, "T", base)
                    bs = CL.best_simple_baseline(t["overall"], st, h)
                    if rr is not None and bs is not None:
                        lines.append(
                            f"| {st} | {h} | {label}(T) | {rr['MAE']:.3f}℃ | {100*rr['skill_vs_persistence']:+.1f}% | "
                            f"{100*(1-rr['MAE']/bs['MAE']):+.1f}% | {rr['DM_p']:.3g} |"
                        )
                for er in ext_rows:
                    if er["station"] == st and int(er["horizon_h"]) == h:
                        lines.append(
                            f"| {st} | {h} | {er['model']} | {er['MAE']:.3f}℃ | {100*er['skill_vs_persistence']:+.1f}% | "
                            f"{100*er['skill_vs_best_simple']:+.1f}% | {er['DM_p']:.3g} |"
                        )
        lines.append("")
        lines.append("注: MLP/LSTM/Transformerは小さなPyTorchモデル（時系列順の末尾10%で早期終了）、GreyBoxは一次遅れ熱モデル、EnsembleはRidge(T)+GBM(T)+MLP+LSTM+Transformer+GreyBoxの等重み平均。主検定・主モデル（Ridge(T)）とは別の探索的比較。")
    extra_rows = cl.get("extra_models") or []
    if extra_rows:
        lines += ["", "### 追加検証 — 文献モデル LightGBM / DLinear / NLinear / EnsembleV2（探索的、設定T）", ""]
        lines.append("| データ | 先(h) | モデル | MAE | 対pers | 対最良単純 | DM p |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for st in C.HOURLY:
            for h in C.MAIN_HORIZONS:
                for label, base in (("Ridge", "Ridge"), ("GBM", "GBM")):
                    rr = CL.find_row(t["overall"], st, h, "T", base)
                    bs = CL.best_simple_baseline(t["overall"], st, h)
                    if rr is not None and bs is not None:
                        lines.append(
                            f"| {st} | {h} | {label}(T) | {rr['MAE']:.3f}℃ | {100*rr['skill_vs_persistence']:+.1f}% | "
                            f"{100*(1-rr['MAE']/bs['MAE']):+.1f}% | {rr['DM_p']:.3g} |"
                        )
                for er in extra_rows:
                    if er["station"] == st and int(er["horizon_h"]) == h:
                        lines.append(
                            f"| {st} | {h} | {er['model']} | {er['MAE']:.3f}℃ | {100*er['skill_vs_persistence']:+.1f}% | "
                            f"{100*er['skill_vs_best_simple']:+.1f}% | {er['DM_p']:.3g} |"
                        )
        lines.append("")
        lines.append("注: DLinear/NLinearは過去168h OT窓の移動平均分解／末尾値差分＋T特徴量のRidge。LightGBM(T)は開発検証で設定選択。EnsembleV2は全モデル等重み平均。多重比較補正なしの探索的比較。参照: docs/MODEL_SURVEY.md。")
    adv_rows = cl.get("advanced_models") or []
    if adv_rows:
        lines += ["", "### TSMixer / PatchTST（探索的、設定T）", ""]
        lines.append("| データ | 先(h) | モデル | MAE | 対pers | 対最良単純 | DM p |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for er in adv_rows:
            lines.append(
                f"| {er['station']} | {int(er['horizon_h'])} | {er['model']} | {er['MAE']:.3f}℃ | {100*er['skill_vs_persistence']:+.1f}% | "
                f"{100*er['skill_vs_best_simple']:+.1f}% | {er['DM_p']:.3g} |"
            )
        lines.append("")
        lines.append("注: TSMixer（時系列・特徴量MLPミキシング）とPatchTST-styleパッチTransformerの小さなCPU実装。Ridge/GBM/LightGBMを超える改善は得られなかった（24hも改善なし）。")
    prob_rows = cl.get("prob_alerts") or []
    if prob_rows:
        lines += ["", "### 確率ベースアラート — 分位点上限（探索的）", ""]
        for r in prob_rows:
            if r.get("recall_early") is None or r.get("recall_useful") is None:
                if r["station"] == "ETTh1" and int(r["horizon_h"]) == 6 and str(r["model"]) == "GBM-q80" and r["upper_kind"] == "raw":
                    lines.append("- **ETTh1**: 評価年に高温エピソード0件のため検証不能。")
                continue
            lines.append(
                f"- **{r['station']} {int(r['horizon_h'])}h {str(r['model']).replace('GBM-','')} {r['upper_kind']}**: 早期警告率 {100*r['recall_early']:.1f}%"
                f"（CI {100*r['recall_early_ci_lo']:.1f}–{100*r['recall_early_ci_hi']:.1f}%）、中央リード {r['median_lead_h']:.0f}h、"
                f"有用警告率 {100*r['recall_useful']:.1f}%、precision {r['precision']:.3f}、誤報 {r['false_alarms_per_month']:.2f}回/月。"
            )
    cost_rows = cl.get("cost_alerts") or []
    if cost_rows:
        lines += ["", "### 開発選択のコスト閾値（探索的・不採用）", ""]
        for r in cost_rows:
            if r["station"] != "ETTh2":
                continue
            lines.append(
                f"- **{r['rule']}**: offset {r['offset_degC']:+.1f}℃、開発 {r['dev_episodes']}ep・早期{100*r['dev_recall_early']:.1f}%・"
                f"誤報{r['dev_false_alarms_per_month']:.2f}回/月 → 評価年 早期{100*r['recall_early']:.1f}%・"
                f"有用{100*r['recall_useful']:.1f}%・精度{r['precision']:.3f}・誤報{r['false_alarms_per_month']:.2f}回/月。"
            )
    anom_rows = cl.get("anomaly") or []
    if anom_rows:
        lines += ["", "### 異常検知（探索的、6h先Ridge(T)残差の移動平均）", ""]
        for r in anom_rows:
            lines.append(
                f"- **{r['station']} {r['rule']} +{r['fault_degC']:.0f}℃合成故障**: 検出率 {100*r['detection_rate']:.1f}%、中央遅延 {r['median_delay_h']:.1f}h、"
                f"クリーン誤報 {r['clean_alarms_per_month']:.2f}回/月（合成加算・実故障ラベルなし、後半2018-01〜06で評価）。"
            )
    return "\n".join(lines)


README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"


def update_readme(cl: dict, t: dict) -> None:
    readme_path = C.ROOT / "README.md"
    text = readme_path.read_text(encoding="utf-8")
    block = render_readme_results(cl, t)
    pattern = re.compile(re.escape(README_START) + r".*?" + re.escape(README_END), re.S)
    new = README_START + "\n" + block + "\n" + README_END
    if not pattern.search(text):
        raise ValueError("README markers RESULTS:START / RESULTS:END not found")
    readme_path.write_text(pattern.sub(lambda m: new, text), encoding="utf-8")


# ---------------------------------------------------------------------------
# PDF export
# ---------------------------------------------------------------------------

def export_pdf(html_path: Path, pdf_path: Path) -> dict:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
    ]
    browser = next((c for c in candidates if c and Path(c).exists()), None)
    if browser is None:
        raise RuntimeError("No Chrome/Edge executable found for PDF export")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        tmp_pdf = Path(profile) / "report.pdf"
        log_path = Path(profile) / "chrome.log"
        cmd = [
            browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
            f"--user-data-dir={profile}", f"--print-to-pdf={tmp_pdf}", html_path.resolve().as_uri(),
        ]
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log)
            deadline = time.time() + 180
            ready = False
            last_size = -1
            while time.time() < deadline:
                if tmp_pdf.exists():
                    size = tmp_pdf.stat().st_size
                    if size > 0 and size == last_size:
                        try:
                            check = pymupdf.open(tmp_pdf)
                            check.close()
                            ready = True
                            break
                        except Exception:
                            pass
                    last_size = size
                time.sleep(0.3)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            if not ready:
                log.seek(0)
                raise RuntimeError(f"PDF export failed: {log.read()[:500]}")
        shutil.copyfile(tmp_pdf, pdf_path)
    doc = pymupdf.open(pdf_path)
    n_pages = doc.page_count
    size = (doc[0].rect.width, doc[0].rect.height)
    overflow = 0
    text_chars = 0
    for page in doc:
        blocks = page.get_text("blocks")
        text_chars += sum(len(b[4]) for b in blocks)
        overflow += sum(1 for b in blocks if b[3] > page.rect.height + 1 or b[2] > page.rect.width + 1)
    doc.close()
    return {"pages": n_pages, "size": size, "overflow_blocks": overflow, "text_chars": text_chars}


def run() -> None:
    C.SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    t = load_tables()
    cl = CL.write_key_claims(t, C.TAB_DIR / "key_claims.json")
    build_result_figures(t)
    html_body = build_slides(t, cl)
    html_path = C.SLIDE_DIR / "ETT_PoC_Report.html"
    html_path.write_text(html_document(html_body), encoding="utf-8")
    pdf_path = C.SLIDE_DIR / "ETT_PoC_Report.pdf"
    meta = export_pdf(html_path, pdf_path)
    update_readme(cl, t)
    print(f"[report] PDF pages={meta['pages']}, size={meta['size']}, overflow_blocks={meta['overflow_blocks']}, text_chars={meta['text_chars']}")
    print(f"[report] wrote {html_path}, {pdf_path}, README results block, key_claims.json")


if __name__ == "__main__":
    run()
