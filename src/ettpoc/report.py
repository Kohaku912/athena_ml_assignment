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

BLUE = "#1f77b4"
RED = "#d62728"
GREEN = "#2ca02c"
ORANGE = "#e67e22"
GRAY = "#7f7f7f"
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

    # 1) skill vs strongest simple baseline by horizon
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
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
    fig, axes = plt.subplots(1, len(C.HOURLY), figsize=(11, 3.5), sharey=False)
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
        fig, axes = plt.subplots(len(stations_with), len(C.MAIN_HORIZONS), figsize=(11, 3.9 * len(stations_with)), squeeze=False)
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
        f'<div class="kicker">{kicker}</div>'
        f'<h1 class="message">{message}</h1>'
        f'<div class="body">{body}</div>'
        f"</section>"
    )


def _bullets(items, cls="bullets") -> str:
    return f'<ul class="{cls}">' + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: Arial, "Yu Gothic", "Meiryo", "Noto Sans JP", sans-serif; color: #1d232b; background: #ffffff; }
.slide { width: 13.333in; height: 7.5in; padding: 0.42in 0.55in 0.36in 0.6in; page-break-after: always; position: relative; overflow: hidden; background: #ffffff; counter-increment: slide; }
.slide::after { content: counter(slide); position: absolute; right: 0.28in; bottom: 0.14in; font-family: Arial, sans-serif; font-size: 9.5px; line-height: 1; color: #5b6b7c; }
.slide:last-child { page-break-after: auto; }
.slide::before { content: ""; position: absolute; left: 0; top: 0; width: 0.16in; height: 7.5in; background: #1f4e79; }
.kicker { font-size: 10.5px; letter-spacing: 0.08em; color: #5b6b7c; margin-bottom: 4px; }
.message { font-size: 24px; line-height: 1.25; margin: 0 0 9px 0; color: #14324f; font-weight: 700; }
.body { font-size: 14.3px; line-height: 1.42; }
.bullets { margin: 5px 0 0 0; padding-left: 18px; }
.bullets li { margin-bottom: 4px; }
.two { display: flex; gap: 18px; align-items: flex-start; }
.col { flex: 1; min-width: 0; }
.col.w45 { flex: 0 0 45%; }
.col.w46 { flex: 0 0 46%; }
.col.w50 { flex: 0 0 49%; }
.col.w52 { flex: 0 0 52%; }
.col.w54 { flex: 0 0 54%; }
.col.w55 { flex: 0 0 55%; }
.col.w40 { flex: 0 0 40%; }
.col.w60 { flex: 0 0 60%; }
.fig { width: 100%; max-height: 3.9in; object-fit: contain; display: block; margin: 2px auto; }
.fig.tall { max-height: 4.4in; }
.fig.small { max-height: 2.9in; }
table { border-collapse: collapse; width: 100%; font-size: 11.4px; line-height: 1.28; margin: 3px 0 6px 0; }
th { background: #eaf0f6; color: #14324f; text-align: left; padding: 3px 5px; border-bottom: 1.5px solid #b9c8d8; font-weight: 600; }
td { padding: 2px 5px; border-bottom: 0.6px solid #dde5ed; vertical-align: top; }
table.compact { font-size: 10.2px; line-height: 1.2; }
table.compact th, table.compact td { padding: 1.6px 4px; }
tr:nth-child(even) td { background: #f7f9fc; }
.callout { background: #f1f6fb; border-left: 4px solid #1f4e79; padding: 8px 12px; margin: 6px 0; font-size: 12.3px; }
.kpi-row { display: flex; gap: 10px; margin: 6px 0 8px 0; }
.kpi { flex: 1; background: #f4f7fb; border: 0.8px solid #d5e0eb; border-radius: 5px; padding: 8px 10px; }
.kpi .label { font-size: 10.5px; color: #5b6b7c; }
.kpi .value { font-size: 20px; font-weight: 700; color: #14324f; line-height: 1.2; }
.kpi .sub { font-size: 10.3px; color: #4b5b6b; }
.title-slide { display: flex; flex-direction: column; justify-content: center; padding-left: 0.9in; }
.title-slide .kicker { font-size: 13px; margin-bottom: 14px; }
.title-slide .big { font-size: 40px; font-weight: 800; color: #14324f; line-height: 1.25; margin-bottom: 14px; }
.title-slide .sub { font-size: 18px; color: #3d4b5a; margin-bottom: 28px; }
.title-slide .meta { font-size: 13px; color: #5b6b7c; line-height: 1.7; }
.note { font-size: 11px; color: #5b6b7c; margin-top: 3px; line-height: 1.4; }
.slide.appendix .body { font-size: 12.2px; line-height: 1.4; }
.slide.appendix .message { font-size: 20px; }
.slide.appendix table { font-size: 10.6px; }
.slide.appendix .note { font-size: 10.5px; }
.small { font-size: 10.5px; color: #4b5b6b; }
.pos { color: #0b6b2b; font-weight: 600; }
.neg { color: #a61b1b; font-weight: 600; }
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
        '<div class="kicker">ATHENA TECHNOLOGIES INC. / ML ENGINEER SELECTION ASSIGNMENT / PoC REPORT</div>'
        '<div class="big">変圧器オイル温度の予測 PoC</div>'
        '<div class="sub">数時間先の油温予測は、負荷配分の判断にどこまで価値を出せるか</div>'
        '<div class="meta">対象データ: ETT（Electricity Transformer Temperature） ETTh1 / ETTh2 / ETTm1 / ETTm2<br>'
        '想定クライアント: 電力用変圧器の運用・保全を担当する企業（機械学習の知識あり）<br>'
        '提出物: 実装コード（GitHub Public）および本報告スライド（PDF）</div>'
        "</section>"
    )

    # -------- 2 executive summary --------
    kpis = []
    for st in stations:
        p = prim.loc[(st, 24)]
        kpis.append(
            f'<div class="kpi"><div class="label">24 h先・{st}・Ridge(T)</div>'
            f'<div class="value">{_pct(p["skill_vs_best_simple"])}</div>'
            f'<div class="sub">最良単純予測比 / 対persistence {_pct(p["skill_vs_persistence"])}</div></div>'
        )
    for st in stations:
        p = prim.loc[(st, 6)]
        kpis.append(
            f'<div class="kpi"><div class="label">6 h先・{st}・Ridge(T)</div>'
            f'<div class="value">{_pct(p["skill_vs_best_simple"])}</div>'
            f'<div class="sub">最良単純予測比 / 対persistence {_pct(p["skill_vs_persistence"])}</div></div>'
        )
    a6p = al.get((hot_station, 6, "Ridge"))
    a6s = al.get((hot_station, 6, "GBM"))
    a24p = al.get((hot_station, 24, "Ridge"))
    a24s = al.get((hot_station, 24, "GBM"))
    s2 = _slide(
        "EXECUTIVE SUMMARY",
        "6時間先の平均予測は有望。ただし24時間先の改善は小さく、高温アラートは現時点で実用外。効果を過大に語らない",
        '<div class="kpi-row">' + "".join(kpis) + "</div>"
        + _bullets(
            [
                f"<b>主モデル（事前指定）Ridge(T)</b>: 全天候・12か月で、最良単純予測比の削減率は 6h先 {stations[0]} {_pct(P(stations[0],6,'skill_vs_best_simple'))} / {stations[1]} {_pct(P(stations[1],6,'skill_vs_best_simple'))}、24h先 {stations[0]} {_pct(P(stations[0],24,'skill_vs_best_simple'))} / {stations[1]} {_pct(P(stations[1],24,'skill_vs_best_simple'))}。24h先は小さく、特にETTh2は{_pct(P(stations[1],24,'skill_vs_best_simple'))}程度。",
                f"<b>確認的検定</b>: 主モデルRidge(T)の4比較（2変圧器×6/24h、対persistence）はHolm補正後も{sig_text}（最大 p={_p(holm_max)}）。ただし有意性は効果の大きさを意味しない。",
                f"<b>ベースラインの注意</b>: ETTh2の6〜12hでは季節ナイーブがpersistenceより強い。12hのRidge(T)は対persistence {_pct(CL.find_row(overall, stations[1], 12, 'T', 'Ridge')['skill_vs_persistence'])}ではなく、最良単純予測比では {_pct(_bskill(overall, stations[1], 12, 'T', 'Ridge')[0])}。本報告は最良単純予測比を主に示す。",
                f"<b>高温アラート（{hot_station}、余裕幅0℃が主結果、{int(a6p['episodes'])}エピソード）</b>: 6h先は Ridge(T) 早期警告 {_pct_raw(a6p['recall_early'])}、GBM(T) {_pct_raw(a6s['recall_early'])}（中央リード {_num(a6s['median_lead_h'],0)}h）。24h先は Ridge(T) {_pct_raw(a24p['recall_early'])} / GBM(T) {_pct_raw(a24s['recall_early'])}、12h以上前の有用警告は {_pct_raw(a24p['recall_useful'])} / {_pct_raw(a24s['recall_useful'])} にとどまる。",
                f"<b>安全マージン（q90、最良単純予測比）</b>: 6h先 {hot_station} は {_num(val_cl[(hot_station,6,'Ridge')]['buffer90_best_simple'])}℃ → Ridge(T) {_num(val_cl[(hot_station,6,'Ridge')]['buffer90_model'])}℃（{_num(val_cl[(hot_station,6,'Ridge')]['reduction_vs_best_simple'])}℃削減）。persistence比の削減（{_num(val_cl[(hot_station,6,'Ridge')]['reduction_vs_persistence'])}℃）は過大評価になる。"
                + (f" 追加モデルLightGBM(T)では {_num(float(ve[(ve.station==hot_station)&(ve.horizon_h==6)&(ve.model=='LightGBM')]['buffer90_best_simple'].iloc[0]))}℃ → {_num(float(ve[(ve.station==hot_station)&(ve.horizon_h==6)&(ve.model=='LightGBM')]['buffer90_model'].iloc[0]))}℃（{_num(float(ve[(ve.station==hot_station)&(ve.horizon_h==6)&(ve.model=='LightGBM')]['reduction_vs_best_simple'].iloc[0]))}℃削減、探索的）。" if len(ve[(ve.station==hot_station)&(ve.horizon_h==6)&(ve.model=='LightGBM')]) else ""),
                f"<b>月次安定性</b>: 年平均で良くても月単位では崩れる（ETTh1 6hのRidge(T)は2018-01に {_num(ms_cl[(ms_cl.station=='ETTh1')&(ms_cl.horizon_h==6)&(ms_cl.baseline_mode=='best_simple')]['worst_diff_pct'].iloc[0],1)}%）。",
                f"<b>探索的（付録A1）</b>: LightGBM(T)は6hで ETTh1 {_num(_all_value(t, 'ETTh1', 6, 'LightGBM')[1], 3)}℃（{_pct(_all_value(t, 'ETTh1', 6, 'LightGBM')[0])}）/ ETTh2 {_num(_all_value(t, 'ETTh2', 6, 'LightGBM')[1], 3)}℃（{_pct(_all_value(t, 'ETTh2', 6, 'LightGBM')[0])}）と主モデルを上回るが、主検定外。24hはRidge(T)とEnsemble(V1)が最良のまま。",
            ]
        )
        + '<div class="callout"><b>推奨</b>: まずは6時間先の点予測と予測区間を、外気温を追加した実機パイロットで検証する。24時間先の高温アラートは、実機の限界温度・コスト・余裕幅を事前登録したうえで再評価する。現時点の結果を「一般的な変圧器の運用改善に使える」と主張しない。'
        '<br><span class="small">注: 主モデルRidge・主設定T・主ホライズン6/24hは事前指定。GBM・B/P設定・他ホライズン・余裕幅スイープは二次的/探索的。高温閾値は開発期間OT 95%分位の代理値。</span></div>',
    )

    # -------- 3 problem & assumptions --------
    s3 = _slide(
        "1. 課題と前提",
        "問いは『当てられるか』ではなく『負荷配分の判断がどう変わるか』。ただし今回は代理指標までが限界",
        '<div class="two"><div class="col w45">'
        + _bullets(
            [
                "<b>現状</b>: 運用者は現在の油温と経験則で負荷配分を決めている。数時間先の油温が見積もれないため、上昇に備えて余裕を大きく取り、変圧器の能力を使い切れていない。",
                "<b>検証</b>: ETTデータで数時間先のOTを予測し、負荷運用の判断にどの程度価値が出せそうかを検証する。",
                "<b>課題の明示前提</b>: 計画値と実測値の差は1%未満。t=Tの実測負荷を計画値とみなし、t=Tの油温予測に使用してよい。",
                "<b>クライアント像</b>: 機械学習の知識あり。専門用語可。スライドはメッセージ＆ボディ構成。",
            ]
        )
        + "</div><div class=\"col w55\">"
        + _table(
            ["決めた仮定", "内容"],
            [
                ["予測ホライズン", "主結果は6h・24h。参考として1/3/12h（1時間データ）、ETTmは6/24hの補助"],
                ["主モデル/設定", "Ridge(T)を事前指定。T=B＋t=Tの実測負荷（課題の明示許可）<br>B=厳密、P=(t,T]の計画プロファイル（拡張）、GBMは二次"],
                ["高温基準（代理）", f"開発期間（評価年前）のvalid OT 95%分位。ETTh1 {_num(eda['ETTh1']['alert_threshold_dev_q95'])}℃ / ETTh2 {_num(eda['ETTh2']['alert_threshold_dev_q95'])}℃"],
                ["データ品質", "31日全列凍結・固着・スパイクを異常として学習・評価から除外（事後判定）。入力センサ固着時は現在値維持にフォールバック"],
                ["検証期間", "2017-07〜2018-06の12か月。調整・校正・品質判定・アラート閾値は評価開始時点で入手可能なデータのみ"],
                ["高温の代理評価", "ETTh1は評価年に高温時間0件のため高温警告は未検証。ETTh2のみ15エピソード"],
            ],
        )
        + "</div></div>",
    )

    # -------- 4 EDA --------
    f1, f2 = eda.get("ETTh1", {}), eda.get("ETTh2", {})
    qrows = []
    for name in C.ALL_DATA:
        q = qual.loc[name]
        qrows.append(
            [
                name,
                f"{int(q['rows']):,}",
                "15分" if q["freq"] == "15min" else "1時間",
                f"{q['day31_all_channel_flat_dates']}日",
                f"{_num(q['longest_stuck_hours'],1)}h ({q['longest_stuck_channel']})",
                f"{q['bad_target_hours']:,} ({100*q['bad_target_share']:.2f}%)",
            ]
        )
    s4 = _slide(
        "2. EDA",
        "油温は日周期と自己相関が強く、2台で変動の大きさが大きく違う。データには無視できない品質問題がある",
        '<div class="two"><div class="col w55">'
        + _table(["データ", "行数", "間隔", "31日凍結", "最長固着", "異常target行"], qrows)
        + _img("fig_ot_overview.png", "fig small")
        + "</div><div class=\"col w45\">"
        + _bullets(
            [
                "<b>4ファイルの関係</b>: ETTh1/ETTh2は1時間値、ETTm1/ETTm2は同じ変圧器の15分値。毎正時の値は一致（ETTh1=ETTm1, ETTh2=ETTm2）。",
                f"<b>凍結・固着</b>: 両機種とも31日を含む14日が全7列24時間完全に一定。ETTh2のMUFLは1,025時間（約42.7日）固着。OTにもスパイクと長時間一定区間がある。",
                f"<b>ETTh1とETTh2の違い</b>: OTの時間差標準偏差 {_num(f1.get('ot_std_hourly_diff'))}℃ vs {_num(f2.get('ot_std_hourly_diff'))}℃、6時間変化の平均絶対値 {_num(f1.get('mean_abs_change_6h'))}℃ vs {_num(f2.get('mean_abs_change_6h'))}℃、OTの標準偏差 {_num(f1.get('ot_std'))}℃ vs {_num(f2.get('ot_std'))}℃。ETTh2の方がはるかに変動が大きい。",
                f"<b>周期性</b>: OTは日周期が強く、24h先ではpersistence＝前日同時刻が強い。ETTh2の6〜12h先では季節ナイーブの方がpersistenceより良い（12h先のpersistence MAEは季節ナイーブより大きい）。",
                f"<b>負荷との関係</b>: OTとS²の相関は ETTh1 {_num(f1.get('corr_ot_s2'))}、ETTh2 {_num(f2.get('corr_ot_s2'))} と弱い。負荷が主因というより、履歴・周期性・温度の持続性が効く可能性。",
            ]
        )
        + _img("fig_persistence_horizon.png", "fig small")
        + "</div></div>",
    )

    # -------- 5 validation design --------
    s5 = _slide(
        "3. 検証設計",
        "事前に主モデル・主評価を固定し、単純予測に勝てるかを12か月ローリングで確認。探索は主結果と分離した",
        '<div class="two"><div class="col w50">'
        + _bullets(
            [
                "<b>12か月ローリングオリジン</b>: 対象月2017-07〜2018-06。各月のモデルは最初の発行時刻（最初の対象時刻−H）までの正解のみで再学習。月末の正解は使わない。",
                f"<b>事前指定</b>: 主モデル= Ridge（開発検証で{val_n}設定中{val_ridge}設定がRidge最良）、主設定=T（課題の明示許可）、主ホライズン=6h/24h、主比較=2変圧器×2ホライズンの4検定をHolm補正。GBM・B/P・他ホライズン・マージン掃引は二次/探索。",
                "<b>ベースライン</b>: 現在値維持、前日同時刻（24hでは現在値維持と同一）、24時間移動平均。スキルはpersistenceだけでなく『最良単純予測（3者の最小MAE）』比でも示す。",
                "<b>調整</b>: RidgeのαとGBMのハイパーパラメータは2017-03〜2017-06の検証MAEで選択。テスト年は見ない。",
            ]
        )
        + "</div><div class=\"col w50\">"
        + _bullets(
            [
                "<b>検定</b>: 絶対誤差差のDiebold–Mariano検定（HAC h−1ラグ、HLN補正）。主4検定はHolm補正、その他の多数比較は探索的に扱う。",
                "<b>データ品質</b>: 異常targetは採点から除外し、仕様感度として全年のスキルも併記。入力負荷が24h固着またはOTが12h一定なら現在値維持にフォールバックし、フォールバック込み/除くの両方を開示。",
                "<b>予測区間</b>: GBM分位点回帰（5/95%）＋直近60日のCQR（90%）。被覆率と幅を報告。",
                "<b>アラート</b>: 代理閾値=q95。過熱エピソード（24h未満の間隔を結合）単位。主結果は余裕幅0℃、早期警告率（onsetより前）・中央リード・precision・誤報/月。余裕幅0〜10℃の掃引は探索用（付録）。",
                "<b>価値</b>: 片側90%誤差分位q90を必要余裕とし、persistence比と最良単純予測比の両方で削減を算出。さらに仮定つき簡易容量換算（付録定義）を別枠で示す。",
            ]
        )
        + "</div></div>",
    )

    # -------- 6 model & features + ablation --------
    imp_rows = []
    sub_imp = imp[imp.framing == "T"].copy()
    for st in stations:
        for h in C.MAIN_HORIZONS:
            g = sub_imp[(sub_imp.station == st) & (sub_imp.horizon_h == h)]
            if not len(g):
                continue
            full = float(g["val_MAE_full"].iloc[0])
            parts = []
            for grp in ("OT history", "Past loads", "Load at T / plan", "Calendar"):
                gg = g[g.removed_group == grp]
                if len(gg):
                    parts.append(f"{grp}: {_num(float(gg['delta_MAE'].iloc[0]),3)}")
            imp_rows.append([st, f"{h}", _num(full, 3), "<br>".join(parts)])
    imp_notes = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            g = sub_imp[(sub_imp.station == st) & (sub_imp.horizon_h == h)].sort_values("delta_MAE", ascending=False)
            if not len(g):
                continue
            top, bottom = g.iloc[0], g.iloc[-1]
            imp_notes.append(
                f"{st} {h}h: 最大 <b>{top['removed_group']}</b>（除去で検証MAE {top['delta_MAE']:+.3f}℃）、最小 {bottom['removed_group']}（{bottom['delta_MAE']:+.3f}℃）"
            )
    s6 = _slide(
        "4. モデルと特徴量",
        "特徴量の寄与は変圧器で異なる。負荷特徴は小さいか負で、ETTh2 6hはカレンダー依存が突出している",
        '<div class="two"><div class="col w50">'
        + _bullets(
            [
                "<b>目的変数</b>: ΔOT = OT(T) − OT(t)。水準より定常性が高く年次ドリフトの影響を受けにくい。",
                "<b>特徴量（B）</b>: OT履歴（差分1〜168h、24h/168h平均からの乖離、標準偏差、範囲）、負荷履歴（6チャネル現在値、S²=HUFL²+HULL²の指数平滑3/12/48h、差分・平均・最大）、Tのカレンダー。",
                "<b>T設定</b>: 上記＋t=Tの負荷（6チャネル、S²）。<b>P設定（拡張）</b>: ＋(t,T]のS²平均・最大・指数平滑の前進値。",
                "<b>モデル</b>: Ridge（標準化＋L2）を主モデル、HistGradientBoostingRegressor（sklearn）を二次モデルとする。15分データはRidgeのみ補助検証。深層モデル・物理グレーボックス・アンサンブルは未実施（限界参照）。",
            ]
        )
        + '<div class="note">開発検証（2017-03〜06）のRidge(T)に対する特徴量グループのleave-one-group-out（再学習あり）。値は除去時の検証MAE増加（℃、大きいほど寄与が大きい、負は除去で改善）。</div>'
        + "</div><div class=\"col w50\">"
        + _table(["データ", "先(h)", "検証MAE(full)", "グループ除去時のMAE増加"], imp_rows)
        + "<div class=\"callout\"><b>読み方</b>: 寄与が最大のグループは設定で異なる（以下）。"
        + "<br>".join(imp_notes)
        + "<br>負荷履歴・t=Tの負荷の寄与は小さく、除去で改善する場合すらある。特にETTh2 6h(T)はカレンダー除去で検証MAEが大きく増加し、季節・時刻への依存が強い（年をまたぐ運用・気候変化で崩れるリスク）。「物理に基づく負荷特徴を入れれば伸びる」という主張は今回のデータでは支持されない。</div>"
        + _img("fig_seasonal_daily.png", "fig small")
        + "</div></div>",
    )

    # -------- 7 main results --------
    rows7 = []
    for st in stations:
        for h in C.HORIZONS_HOURLY:
            p = CL.find_row(overall, st, h, "-", "Persistence")
            sn = CL.find_row(overall, st, h, "-", "SeasonalNaive")
            ma = CL.find_row(overall, st, h, "-", "MovingAvg24")
            bs = CL.best_simple_baseline(overall, st, h)
            rb = CL.find_row(overall, st, h, "B", "Ridge")
            rt = CL.find_row(overall, st, h, "T", "Ridge")
            gt = CL.find_row(overall, st, h, "T", "GBM")
            if p is None or bs is None:
                continue
            def sb(r):
                if r is None:
                    return "—"
                return _pct(1 - r["MAE"] / bs["MAE"])
            star = ""
            if (st, h) in prim.index:
                star = " *" if prim.loc[(st, h), "DM_p_holm_family"] < 0.05 else ""
            rows7.append(
                [
                    st, h, _num(p["MAE"]), _num(sn["MAE"]), _num(ma["MAE"]), f"{_num(bs['MAE'])} ({bs['model'][:4]})",
                    _num(rt["MAE"]) if rt is not None else "—",
                    _pct(rt["skill_vs_persistence"]) if rt is not None else "—",
                    f"{sb(rt)}{star}", sb(gt), sb(rb),
                ]
            )
    prim_rows = []
    for _, r in pt[pt.family == "primary"].sort_values(["station", "horizon_h"]).iterrows():
        ci_low = r.get("skill_ci_low", np.nan)
        ci_high = r.get("skill_ci_high", np.nan)
        ci_txt = f"{_pct(r['skill_vs_persistence'])}<br><span class='small'>[CI {_pct_raw(ci_low)}–{_pct_raw(ci_high)}]</span>" if pd.notna(ci_low) and pd.notna(ci_high) else _pct(r["skill_vs_persistence"])
        prim_rows.append(
            [
                r["station"], f"{int(r['horizon_h'])}", _num(r["MAE"]), _num(r["persistence_MAE"]),
                ci_txt, f"{_num(r['best_simple_MAE'])} ({r['best_simple_model'][:4]})",
                _pct(r["skill_vs_best_simple"]), _p(r["DM_p"]), _p(r["DM_p_holm_family"]),
            ]
        )
    s7 = _slide(
        "5. 主結果 — 平均精度",
        "事前指定Ridge(T)は6/24hとも有意に改善。ただし24hは小さく、12h ETTh2も最良単純比では約1割",
        '<div class="two"><div class="col w54">'
        + "<b>確認的結果（Ridge(T)、対persistence、主4検定をHolm補正）</b>"
        + _table(["データ", "先(h)", "MAE", "Persist.", "対pers [95%CI]", "最良単純", "対最良単純", "DM p", "Holm p"], prim_rows)
        + "<b>全ホライズン（スキルは最良単純予測比。* は主Holm p<0.05）</b>"
        + _table(
            ["データ", "先", "Persist.", "季節NA", "MA24", "最良単純", "Ridge(T)", "対pers", "Ridge(T)対最良", "GBM(T)対最良", "Ridge(B)対最良"],
            rows7,
            cls="compact",
        )
        + f'<div class="note">赤字/太字は最良単純予測比。ETTh2の6h/12hでは季節ナイーブがpersistenceより強く、persistence比だけだと改善を過大に見せる（例: 12h Ridge(T) 対pers {_pct(CL.find_row(overall, "ETTh2", 12, "T", "Ridge")["skill_vs_persistence"])} → 対最良単純 {_pct(_bskill(overall, "ETTh2", 12, "T", "Ridge")[0])}）。</div>'
        + "</div><div class=\"col w46\">"
        + _img("fig_results_skill.png", "fig")
        + _bullets(
            [
                f"<b>24h</b>: Ridge(T)は ETTh1 {_pct(P(stations[0],24,'skill_vs_persistence'))}、ETTh2 {_pct(P(stations[1],24,'skill_vs_persistence'))}（対persistence=対最良単純）。効果は小さく、実用には追加情報が必要。",
                f"<b>6h</b>: Ridge(T) 対最良単純は ETTh1 {_pct(P(stations[0],6,'skill_vs_best_simple'))}、ETTh2 {_pct(P(stations[1],6,'skill_vs_best_simple'))}。ETTh2はpersistence比だと {_pct(P(stations[1],6,'skill_vs_persistence'))} に見えるが、季節ナイーブ比では {_pct(P(stations[1],6,'skill_vs_best_simple'))}。",
                f"<b>二次モデルGBM(T)</b>: 6hは ETTh1 {_pct(S(stations[0],6,'skill_vs_best_simple'))}、ETTh2 {_pct(S(stations[1],6,'skill_vs_best_simple'))} でRidge(T)を上回る場面がある一方、24hは ETTh1 {_pct(S(stations[0],24,'skill_vs_best_simple'))}、ETTh2 {_pct(S(stations[1],24,'skill_vs_best_simple'))}。主モデルをテスト後に差し替えない。",
                f"<b>ETTh1とETTh2の差</b>: ETTh2はOTの6h変化が大きくpersistenceが弱いため、相対スキルが大きく見える。ETTh1はもともとpersistenceが強い。",
                f"<b>探索的（付録A1）</b>: LightGBM(T)は6hで ETTh1 {_pct(_all_value(t, 'ETTh1', 6, 'LightGBM')[0])} / ETTh2 {_pct(_all_value(t, 'ETTh2', 6, 'LightGBM')[0])} と主モデルを上回る。主モデル・主検定はRidge(T)のまま。",
            ]
        )
        + "</div></div>",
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
        "因果的な適応閾値で誤報は減るが、小さい冷却異常の検出は落ちる。トレードオフのまま探索段階",
        '<div class="two"><div class="col w46">'
        + "<b>合成冷却故障（+Δ℃を12hランプ＋36h保持で付加）の検出率</b>"
        + _table(["データ", "閾値規則", "クリーン誤報/月"] + [f"+{d:.0f}℃" for d in sizes], anom_rows)
        + f'<div class="note">信号: 6h先 Ridge(T) 予測の残差（実測−予測）。固定q99は6h移動平均・2017-07〜12で較正、因果則は24h移動平均・過去30日の99.8%分位を1時間ごとに更新（shift 1h）。後半2018-01〜06で評価。'
        '合成故障は実測OTに加算する仮想的なもので、実故障・実メンテナンス履歴のラベルではない。判定は移動平均が閾値超え。</div>'
        + "</div><div class=\"col w54\">"
        + _bullets(
            [
                f"<b>誤報の改善</b>: {hot_station} のクリーン誤報は固定q99 {_num(float(fix2['clean_alarms_per_month'].iloc[0]),2)}回/月 → 因果30d q99.9 {_num(float(adapt2['clean_alarms_per_month'].iloc[0]),2)}回/月。残差分布の変化に追従できる。",
                f"<b>検出とのトレードオフ</b>: {hot_station} の適応則検出率は +3℃ {_det(adapt2,3.0)}、+5℃ {_det(adapt2,5.0)}、+8℃ {_det(adapt2,8.0)}、+12℃ {_det(adapt2,12.0)}、+20℃ {_det(adapt2,20.0)}。固定q99（+3℃ {_det(fix2,3.0)}、+5℃ {_det(fix2,5.0)}、+8℃ {_det(fix2,8.0)}）より小さい故障に弱い。",
                "<b>ETTh1</b>: 適応則でも +3℃ 95%以上を検出し、誤報は約1回/月。ETTh2は残差のばらつきが大きく、閾値を上げざるを得ない。",
                "<b>限界</b>: 実故障ラベル・故障コスト・冷却方式がない。合成加算の単純モデル。実運用の異常検知モデルではなく、『残差に信号はあるが閾値設計が課題』まで。",
                "<b>探索的</b>: 主結果・主検定には含めない。固定q99の詳細と全故障サイズは outputs/tables/results_anomaly.csv。",
            ]
        )
        + "</div></div>",
    )

    # -------- 8 monthly stability --------
    ms_rows = []
    for st in stations:
        for h in (6, 12, 24):
            r = ms_cl[
                (ms_cl.station == st) & (ms_cl.horizon_h == h) & (ms_cl.baseline_mode == "best_simple")
            ]
            rp = ms_cl[
                (ms_cl.station == st) & (ms_cl.horizon_h == h) & (ms_cl.baseline_mode == "persistence")
            ]
            if not len(r):
                continue
            r = r.iloc[0]
            rp = rp.iloc[0] if len(rp) else r
            ms_rows.append(
                [
                    st, f"{h}", r["baseline"], f"{int(r['wins'])}/{int(r['months'])}", _pct(r["median_skill_pct"]/100),
                    f"{r['worst_month']} ({_num(r['worst_diff_pct'],1)}%)", _pct(rp["median_skill_pct"]/100),
                ]
            )
    s8 = _slide(
        "6. 月次安定性",
        "年平均の改善は月ごとに均一ではない。冬の月に大きく崩れる設定があり、監視と再学習なしには運用できない",
        '<div class="two"><div class="col w50">'
        + "<b>Ridge(T)の月次スキル（対最良単純予測）</b>"
        + _table(["データ", "先(h)", "基準", "勝った月", "中央値", "最悪月", "対pers中央値"], ms_rows)
        + _bullets(
            [
                f"ETTh1 6hは2018-01に大きく負ける（{_num(ms_cl[(ms_cl.station=='ETTh1')&(ms_cl.horizon_h==6)&(ms_cl.baseline_mode=='best_simple')]['worst_diff_pct'].iloc[0],1)}%）。年平均の改善は特定月の寄与が大きい。",
                f"ETTh2 24hは{int(ms_cl[(ms_cl.station=='ETTh2')&(ms_cl.horizon_h==24)&(ms_cl.baseline_mode=='best_simple')]['wins'].iloc[0])}/{int(ms_cl[(ms_cl.station=='ETTh2')&(ms_cl.horizon_h==24)&(ms_cl.baseline_mode=='best_simple')]['months'].iloc[0])}か月しか勝てず、最悪月は {_num(ms_cl[(ms_cl.station=='ETTh2')&(ms_cl.horizon_h==24)&(ms_cl.baseline_mode=='best_simple')]['worst_diff_pct'].iloc[0],1)}%。",
                "月ごとの結果は全12か月を outputs/tables/results_monthly.csv に保存している。",
            ]
        )
        + "</div><div class=\"col w50\">"
        + _img("fig_monthly_skill.png", "fig")
        + '<div class="note">y軸は月次MAEの削減率（%、正で改善）。基準は各ホライズンの最良単純予測（6h/12h ETTh2は季節ナイーブ、それ以外はpersistenceか季節ナイーブ）。年平均の表だけを見ると最悪月の崩れを見落とす。</div>'
        + "</div></div>",
    )

    # -------- 9 high-temp & alerts --------
    hot_rows = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            p = CL.find_row(overall, st, h, "-", "Persistence")
            rr = CL.find_row(overall, st, h, "T", "Ridge")
            gg = CL.find_row(overall, st, h, "T", "GBM")
            if p is None:
                continue
            if p["n_hot"] == 0:
                hot_rows.append([st, h, 0, "—", "—", "—", "高温データなし"])
            else:
                hot_rows.append(
                    [st, h, int(p["n_hot"]), _num(p["MAE_hot_persistence"]), _num(rr["MAE_hot"]), _num(gg["MAE_hot"]), "Ridge(T) / GBM(T)"]
                )
    al_rows = []
    for h in C.MAIN_HORIZONS:
        for model in (CL.PRIMARY_MODEL, CL.SECONDARY_MODEL):
            a = al.get((hot_station, h, model))
            if a is None:
                continue
            al_rows.append(
                [
                    h, model + "(T)", int(a["episodes"]), _pct_raw(a["recall_early"]),
                    f"{_pct_raw(a['recall_early_ci_lo'])}–{_pct_raw(a['recall_early_ci_hi'])}",
                    _num(a["median_lead_h"], 0),
                    f"{_pct_raw(a['recall_useful'])} ({a['useful_lead_h']}h+)",
                    _num(a["precision"]), _num(a["false_alarms_per_month"]),
                ]
            )
        for name in ("Persistence", "SeasonalNaive"):
            a = alerts[
                (alerts.station == hot_station) & (alerts.horizon_h == h) & (alerts.framing == "-")
                & (alerts.model == name) & (alerts.margin == 0)
            ]
            if len(a):
                a = a.iloc[0]
                al_rows.append([h, name, int(a["episodes"]), _pct_raw(a["recall_early"]), f"{_pct_raw(a['recall_early_ci_lo'])}–{_pct_raw(a['recall_early_ci_hi'])}", _num(a["median_lead_h"], 0), f"{_pct_raw(a['recall_useful'])} ({min(12,max(1,h//2))}h+)", _num(a["precision"]), _num(a["false_alarms_per_month"])])
    lgb_alert_bits = []
    if len(al_extra):
        for hh in C.MAIN_HORIZONS:
            g = al_extra[(al_extra.station == hot_station) & (al_extra.horizon_h == hh) & (al_extra.model == "LightGBM")]
            if len(g):
                g = g.iloc[0]
                lgb_alert_bits.append(
                    f"{hh}h早期 {_pct_raw(g['recall_early'])}（CI {_pct_raw(g['recall_early_ci_lo'])}–{_pct_raw(g['recall_early_ci_hi'])}、中央リード {_num(g['median_lead_h'],1)}h、precision {_num(g['precision'],3)}、誤報 {_num(g['false_alarms_per_month'],2)}回/月）"
                )
    p24_90 = prob[(prob.station == hot_station) & (prob.horizon_h == 24) & (prob.model == "GBM-q90") & (prob.upper_kind == "raw")] if len(prob) else pd.DataFrame()
    p24_90 = p24_90.iloc[0] if len(p24_90) else None
    p24_conf90 = prob[(prob.station == hot_station) & (prob.horizon_h == 24) & (prob.model == "GBM-q90") & (prob.upper_kind == "conformal")] if len(prob) else pd.DataFrame()
    p24_conf90 = p24_conf90.iloc[0] if len(p24_conf90) else None
    prob_bullet = (
        f"<b>確率ベース（付録A7）</b>: 24h点予測の余裕幅0℃は早期 {_pct_raw(a24s['recall_early'])}（12h以上 {_pct_raw(a24s['recall_useful'])}）だが、"
        f"90%上限（q90 raw）なら早期 {_pct_raw(p24_90['recall_early'])}（12h以上 {_pct_raw(p24_90['recall_useful'])}、中央リード {_num(p24_90['median_lead_h'],0)}h）、誤報 {_num(p24_90['false_alarms_per_month'],2)}回/月。"
        "誤報コスト次第の候補。"
        if p24_90 is not None
        else ""
    )
    hot6_p = CL.find_row(overall, hot_station, 6, "-", "Persistence")
    hot6_r = CL.find_row(overall, hot_station, 6, "T", "Ridge")
    hot6_g = CL.find_row(overall, hot_station, 6, "T", "GBM")
    hot24_p = CL.find_row(overall, hot_station, 24, "-", "Persistence")
    hot24_r = CL.find_row(overall, hot_station, 24, "T", "Ridge")
    hot24_g = CL.find_row(overall, hot_station, 24, "T", "GBM")
    s9 = _slide(
        "7. 高温域とアラート",
        "6時間先は高温域も大きく改善するが、24時間先の高温アラートは余裕幅0℃では実用外。モデルで結果が大きく違う",
        '<div class="two"><div class="col w47">'
        + f"<b>高温時間帯のMAE（高温 = 開発期間q95超え、{hot_station}は{int(hot24_p['n_hot'])}時間）</b>"
        + _table(["データ", "先(h)", "高温時間", "Persist.", "Ridge(T)", "GBM(T)", "モデル"], hot_rows)
        + f"<b>アラート主結果: {hot_station}、余裕幅0℃、{int(al.get((hot_station,24,'Ridge'), {'episodes':0})['episodes'])}エピソード</b>"
        + _table(["先(h)", "モデル", "エピソード", "早期警告率", "95%CI", "中央リード(h)", "有用警告率", "precision", "誤報/月"], al_rows)
        + '<div class="note">早期警告率 = onsetより前に1回以上警告できたエピソードの割合。有用警告率の基準は min(12, H/2) 時間前（6hは3h、24hは12h）。誤報/月は連続警告時間を1アラームに集約。'
        f"ETTh1は評価年に高温時間0件のため未検証。CIはエピソードのブートストラップ（{int(al.get((hot_station,24,'Ridge'), {'episodes':15})['episodes'])}件）。</div>"
        + "</div><div class=\"col w53\">"
        + _bullets(
            [
                f"<b>高温MAE</b>: 6h先は {hot_station} で Persistence {_num(hot6_p['MAE_hot_persistence'])}℃ → Ridge(T) {_num(hot6_r['MAE_hot'])}℃ / GBM(T) {_num(hot6_g['MAE_hot'])}℃ と大きく改善。24h先は Persistence {_num(hot24_p['MAE_hot_persistence'])}℃ に対し Ridge(T) {_num(hot24_r['MAE_hot'])}℃ / GBM(T) {_num(hot24_g['MAE_hot'])}℃ で、改善しない。",
                f"<b>6hアラート</b>: Ridge(T) は早期警告率 {_pct_raw(a6p['recall_early'])}（CI {_pct_raw(a6p['recall_early_ci_lo'])}–{_pct_raw(a6p['recall_early_ci_hi'])}、中央リード {_num(a6p['median_lead_h'],0)}h）、GBM(T) は {_pct_raw(a6s['recall_early'])}（CI {_pct_raw(a6s['recall_early_ci_lo'])}–{_pct_raw(a6s['recall_early_ci_hi'])}、中央リード {_num(a6s['median_lead_h'],0)}h）。モデルで大きく異なり、Ridgeは弱い。",
                f"<b>24hアラート</b>: Ridge(T) 早期 {_pct_raw(a24p['recall_early'])}（12h以上 {_pct_raw(a24p['recall_useful'])}、中央リード {_num(a24p['median_lead_h'],0)}h）、GBM(T) 早期 {_pct_raw(a24s['recall_early'])}（12h以上 {_pct_raw(a24s['recall_useful'])}、中央リード {_num(a24s['median_lead_h'],0)}h）。<b>翌日計画に使える水準ではない</b>。",
                f"<b>追加モデルLightGBM(T)のアラート（探索的）</b>: " + (" / ".join(lgb_alert_bits) if lgb_alert_bits else "—") + f"。6hはRidge(T)より良いがGBM(T)（早期{_pct_raw(a6s['recall_early'])}）には届かない。",
                prob_bullet,
                "<b>余裕幅スイープ</b>: 余裕幅を足すと警告率は上がるが誤報も増える。評価年で余裕幅を選ぶことはしていない（探索曲線は付録A6）。主結果は余裕幅0℃。",
            ]
        )
        + "</div></div>",
    )

    # -------- 10 intervals, buffer, capacity --------
    iv_rows = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            for fr in ("B", "T"):
                c = intervals[(intervals.station == st) & (intervals.horizon_h == h) & (intervals.framing == fr) & (intervals.kind == "cqr")]
                r = intervals[(intervals.station == st) & (intervals.horizon_h == h) & (intervals.framing == fr) & (intervals.kind == "raw_qr")]
                if len(c):
                    c = c.iloc[0]
                    raw_cov = r.iloc[0]["coverage"] if len(r) else np.nan
                    iv_rows.append([st, h, fr, _pct_raw(raw_cov), _pct_raw(c["coverage"]), _num(c["width"]), f"{int(c['n']):,}"])
    val_rows = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            for model in (CL.PRIMARY_MODEL, CL.SECONDARY_MODEL):
                r = val_cl.get((st, h, model))
                if r is None:
                    continue
                val_rows.append(
                    [st, h, model + "(T)", _num(r["buffer90_persistence"]), _num(r["reduction_vs_persistence"]), r["best_simple_model"], _num(r["buffer90_best_simple"]), _num(r["reduction_vs_best_simple"])]
                )
    cap_rows = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            sub50 = cap_cl[
                (cap_cl.station == st) & (cap_cl.horizon_h == h) & (cap_cl.theta_limit_K == 50.0)
                & (cap_cl.model.isin(["Ridge", "GBM", "LightGBM", "DLinear", "NLinear", "EnsembleV2"]))
            ]
            if not len(sub50):
                continue
            best = sub50.sort_values("uplift_vs_best_simple_pct", ascending=False).iloc[0]
            ridge = sub50[sub50.model == "Ridge"]
            ridge_up = float(ridge.iloc[0]["uplift_vs_best_simple_pct"]) if len(ridge) else np.nan
            a = f"{best['model']}: 対pers {best['uplift_vs_persistence_pct']:+.1f}% / 対最良単純 {best['uplift_vs_best_simple_pct']:+.1f}%"
            a += f"（Ridge(T) 対最良単純 {ridge_up:+.1f}%）"
            cap_rows.append([st, h, _num(best["buffer90"]), a])
    ve = pd.DataFrame(cl.get("value_extra") or [])
    extra_val_notes = []
    for st in stations:
        for h in C.MAIN_HORIZONS:
            g = ve[(ve.station == st) & (ve.horizon_h == h)]
            if len(g):
                b = g.sort_values("reduction_vs_best_simple", ascending=False).iloc[0]
                extra_val_notes.append(
                    f"{st} {h}h: {b['model']} 最良単純 {_num(b['buffer90_best_simple'])}→{_num(b['buffer90_model'])}℃（{_num(b['reduction_vs_best_simple'])}℃削減）"
                )
    s10 = _slide(
        "8. 予測区間・安全マージン・簡易容量換算",
        "区間は90%を満たすが24hは幅広。マージン削減は最良単純比で小さく、容量換算は仮定つき参考値",
        '<div class="two"><div class="col w50">'
        + "<b>90%予測区間（GBM、CQR、12か月プール）</b>"
        + _table(["データ", "先(h)", "設定", "QR被覆率", "CQR被覆率", "CQR幅(℃)", "n"], iv_rows)
        + "<b>安全マージン q90(実測−予測)（低いほど良い・℃）</b>"
        + _table(["データ", "先(h)", "モデル", "persist余裕", "対pers削減", "最良単純", "最良単純余裕", "対最良単純削減"], val_rows)
        + f'<div class="note">追加モデル（探索的）の対最良単純削減: ' + " / ".join(extra_val_notes) + "。</div>"
        + "</div><div class=\"col w50\">"
        + "<b>簡易容量換算（参考・仮定つき、θmax=50K）: 各先で最も容量増加率が大きいモデル</b>"
        + _table(["データ", "先(h)", "q90(℃)", "モデルと容量増加率（対pers / 対最良単純）"], cap_rows)
        + '<div class="note">仮定: 定常状態で上昇 ∝ 負荷^(2×0.8)（IEC 60076-7 ONAN 油指数x≈0.8）、定格上昇θmax=50K（範囲30〜50K）。外気温・実限界温度・冷却方式のデータがないための<b>絵に描いた試算</b>であり、実機の容量価値ではない。'
        '例: ETTh2 6hの対persistence削減は大きく見えるが、最良単純予測（季節ナイーブ）比では小さく、容量増加も数%以下。詳細は outputs/tables/results_capacity.csv。</div>'
        + _bullets(
            [
                "<b>区間</b>: ETTh1は24hでも幅7℃前後だが、ETTh2は24hで幅13℃前後と実運用には広い。CQRは90%付近の被覆率を達成するが、幅を無視して『使える』とは言えない。",
                "<b>安全マージン</b>: 対persistenceの削減℃は、最良単純予測（ETTh2の6h/12hでは季節ナイーブ）を基準にすると大きく縮む。スライド2の数値は最良単純予測比を採用している。",
                "<b>容量換算</b>: 仮定次第で符号・大きさが変わるため、次段階で実機の熱モデル・外気温・限界温度を入れて置き換えるまで、意思決定の根拠にしない。",
            ]
        )
        + "</div></div>",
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
        "計画誤差5%程度なら結論は保つが20%で崩れる。15分データの追加効果は最大でも1割弱。フォールバック・異常除外の影響も開示する",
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
    q = t["quality"].set_index("dataset")
    fb_etth2_24 = float(sens_cl[(sens_cl.station == "ETTh2") & (sens_cl.horizon_h == 24) & (sens_cl.model == "Ridge")]["fallback_share"].iloc[0]) if len(sens_cl[(sens_cl.station == "ETTh2") & (sens_cl.horizon_h == 24) & (sens_cl.model == "Ridge")]) else np.nan
    q1 = float(q.loc["ETTh1", "bad_target_share"]) if "ETTh1" in q.index else np.nan
    q2 = float(q.loc["ETTh2", "bad_target_share"]) if "ETTh2" in q.index else np.nan
    s12 = _slide(
        "9. 限界と課題",
        "今回のPoCは2変圧器・代理閾値・12か月の公開データに限定される。24h点予測は小さく、確率上限アラートは改善余地だが実コスト未検証である",
        '<div class="two"><div class="col w50">'
        + _bullets(
            [
                "<b>データの限界</b>: 変圧器は2台（ETTh1/ETTh2、同一地域・期間）。4ファイルは実質2台×2解像度。別の変圧器・気候・年への一般化は未検証。",
                "<b>外気温がない</b>: 油温の主要な駆動因子である外気温がデータにないため、精度の上限は情報量で制約される。MLモデルの表現力を上げても解決しない可能性が高い。",
                "<b>高温基準が代理値</b>: メーカー限界温度・実警報閾値がないため、開発期間OTの95%分位を仮定。実際の限界では結果が変わる。ETTh1は評価年に高温0時間で高温評価不能。",
                f"<b>高温イベントが少ない</b>: ETTh2の高温エピソードは{int(ep_by.get('ETTh2',0))}件のみ。95%CIは広く、点予測・余裕幅0℃の24hは早期警告 {_pct_raw(a24p['recall_early'])}（Ridge）/ {_pct_raw(a24s['recall_early'])}（GBM）、中央リード {_num(a24p['median_lead_h'],0)}h/{_num(a24s['median_lead_h'],0)}h。"
                + (f"確率上限（q90 raw、付録A7）では早期 {_pct_raw(p24_90['recall_early'])}・12h以上 {_pct_raw(p24_90['recall_useful'])}・誤報 {_num(p24_90['false_alarms_per_month'],2)}回/月まで改善するが、実コスト・実故障での検証はない。" if p24_90 is not None else "実用水準にない。"),
                "<b>余裕幅スイープは探索的</b>: 評価年で余裕幅を選んでいないが、5℃等の結果を運用ルールとして主張しない。",
                "<b>安全マージン・容量換算は仮定つき</b>: q90は誤差分布の事後要約。容量換算は外気温・実限界温度・冷却方式なしの単純な定常モデルであり、実機の価値ではない。",
            ]
        )
        + "</div><div class=\"col w50\">"
        + _bullets(
            [
                f"<b>モデルの範囲</b>: 主モデルはRidge(T)。探索的にMLP・LSTM・Transformer・GreyBox・Ensemble・DLinear・NLinear・LightGBMを主設定T・6/24hで追加実装した（付録A1・A2）。LightGBM(T)は6h両機種で最良を更新（ETTh1 {_num(_all_value(t,'ETTh1',6,'LightGBM')[1],3)}℃ / ETTh2 {_num(_all_value(t,'ETTh2',6,'LightGBM')[1],3)}℃）したが探索的で、24hはRidge(T)/Ensembleを置き換えなかった。異常検知は合成故障の探索のみ（付録A3）。開発検証のleave-one-group-outでは、ETTh1はOT履歴、ETTh2 6hはカレンダーが最大の寄与で、負荷特徴の寄与は小さいか負だった。",
                f"<b>ETTmの扱い</b>: Ridge・6/24hのみの補助。毎正時予測のMAE差は最大改善 {res_gain:+.1f}%・最大悪化 {res_loss:+.1f}%で、15分データの明確な付加価値は示せなかった。",
                f"<b>異常とフォールバック</b>: 31日凍結・固着・スパイクの真値は事後判定で採点から除外（ETTh1 {100*q1:.2f}%、ETTh2 {100*q2:.2f}%）。ETTh2 24hのRidge(T)はスコアの {100*fb_etth2_24:.1f}% がpersistenceフォールバック。除外・フォールバックの感度を付録A4に示すが、運用時の期待誤差は主スキルより悪化し得る。",
                "<b>評価の多重性</b>: 主4検定のみ確認的。GBM/B/P/他ホライズン/アラート余裕幅は探索的で、主結果として主張しない。",
                "<b>再現性</b>: 一連のコマンド（eda→experiment→extended→analysis→anomaly→report）で生成し、テストで主要数値と文書の一致を確認する。PDFは機械的にページ数・テキスト座標のみ検証しており、目視校正はしていない。",
            ]
        )
        + "</div></div>",
    )

    # -------- 13 next steps --------
    s13 = _slide(
        "10. 今後の改善方針と次のアクション",
        "次は実機パイロット。6時間先の点予測と区間から始め、24時間先の高温警告は条件を整えてから再評価する",
        '<div class="two"><div class="col w50">'
        + "<b>推奨する次の一手（優先順）</b>"
        + _bullets(
            [
                "<b>① 6時間先の点予測＋区間のパイロット試験</b>: ETTh2で改善が大きいが、ETTh1型の設備では効果が小さい可能性がある。対象設備の実データで、毎月再学習・フォールバック・監視を含めて検証する。",
                "<b>② データ追加</b>: 外気温（最優先）、実機の警報閾値・限界温度・冷却方式、負荷計画の実績と誤差、故障・保守履歴、複数変圧器。ETTmの15分履歴の付加価値は今回示せなかったため優先度を下げる。",
                "<b>③ アラート運用ルールの事前登録</b>: 余裕幅・閾値・誤報許容回数/月・見逃し許容率を運用前に決め、その固定ルールで評価する。対照は現行の閾値監視と『閾値を下げただけの監視』。24hは現状の結果（早期警告率・リードタイム）を踏まえ、使用しない判断も含める。",
                "<b>④ 容量価値の検証</b>: 外気温と実限界温度、簡易熱モデル（IEC 60076-7等）を用いて℃→許容負荷（MW/MVA）を実データで検証する。今回の容量換算は仮定つき参考値に留める。",
                "<b>⑤ モデル改善</b>: 探索的比較では、等重みアンサンブルが6h ETTh1などで最良を更新した一方、深層単体・GreyBoxは主モデルを置き換えなかった。外気温追加後、粒度の高いチューニング・アンサンブル・系列モデルを同一の12か月検証・同じベースラインで比較する。検証設計（主モデル事前指定・月次開示）は維持する。",
            ]
        )
        + "</div><div class=\"col w50\">"
        + "<b>成功基準（次段階へ進む条件の案・事前登録）</b>"
        + _table(
            ["観点", "合格ライン（案）"],
            [
                ["点予測", "対象ホライズンで、最良単純予測より有意にMAE改善（Holm補正後）。最悪月も許容範囲"],
                ["高温警告", "実機閾値で、エピソード単位の早期警告率・リードタイム・誤報回数/月が運用基準を満たす"],
                ["区間", "90%区間の被覆率85〜95%かつ、運用で使える幅（例: ≤5℃）"],
                ["価値", "安全マージン削減が実機の熱モデルで容量・コストに換算でき、導入コストを上回る"],
                ["運用", "月次再学習、センサ異常時フォールバック、監視、ドリフト検知が回る"],
            ],
        )
        + '<div class="callout"><b>現時点の結論</b>: 主モデルRidge(T)の6h予測は有意で効果も大きいが、24hは小さく、高温アラートは余裕幅0℃では実用外。安全マージン削減は最良単純予測比で小さく、容量価値はまだ仮定の世界。'
        "「有望なのは6時間先の点予測」までが今回のPoCの着地点。</div>"
        + "</div></div>",
    )

    # -------- 14 appendix definitions --------
    s14 = _slide(
        "A5. APPENDIX — 定義・再現",
        "再現手順・定義・データ出典",
        '<div class="two"><div class="col w50">'
        + _bullets(
            [
                "<b>再現</b>: <code>python -m ettpoc.eda</code> → <code>python -m ettpoc.experiment</code> → <code>python -m ettpoc.analysis</code> → <code>python -m ettpoc.report</code>。Python 3.11、依存は requirements.txt。",
                "<b>データ</b>: ETTh1/ETTh2/ETTm1/ETTm2（Zhou et al., AAAI 2021, CC BY-ND 4.0、zhouhaoyi/ETDataset）。配布CSVのSHA-256を検証。",
                "<b>評価期間</b>: 2017-07-01〜2018-06-26（対象時刻）。12か月の月次fold。発行時刻t、対象T=t+H。",
                "<b>異常フラグ</b>: 31日全列凍結（12h以上）、OT 12h以上一定、OT単発スパイク（|OT−中心中央値|>6℃）、負荷列24h以上固着（反力側ゼロは除く）。",
                "<b>アラート定義</b>: 過熱エピソード=OT>閾値の連続区間（24h未満の間隔は結合）。onset前24hが全て観測されている場合のみ採点。早期警告=[onset−H, onset−1]に発報。有用警告=リード≥min(12,H/2)。誤報=発行から対象±6hのいずれも閾値超えでない（全観測時）。",
            ]
        )
        + "</div><div class=\"col w50\">"
        + _bullets(
            [
                "<b>安全マージン</b>: q90(実測−予測)。予測＋マージン ≤ 限界温度を満たすための上乗せ分。persistence比と最良単純予測比の両方を表示。",
                "<b>容量換算</b>: 上昇∝負荷^(2x), x=0.8、定格上昇θmax=50K（感度30〜50K）。許容負荷比 = ((θmax−buffer)/θmax)^(1/(2x))。実機の値ではない。",
                "<b>検定</b>: DM検定（絶対誤差差、HAC h−1ラグ、HLN補正）。主4検定（Ridge(T), 2変圧器×6/24h, 対persistence）をHolm補正。その他は探索的。",
                "<b>ファイル</b>: outputs/tables/ に全表、outputs/figures/ に全図、outputs/predictions/ に主要予測、slides/ に本PDFとHTMLソース。数値の正本は outputs/tables/key_claims.json とREADMEの自動生成ブロック。",
            ]
        )
        + "</div></div>",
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
    )

    s7d = s7d.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s_prob = s_prob.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s7b = s7b.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s7c = s7c.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s11 = s11.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s14 = s14.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s15 = s15.replace('<section class="slide ">', '<section class="slide appendix">', 1)
    s_app = _slide(
        "APPENDIX",
        "付録: 探索的検証・感度・定義。本編の主張（主モデルRidge(T)と主4検定）はここでは変更しない",
        '<div class="two"><div class="col w50">'
        + "<b>収録内容</b>"
        + _bullets(
            [
                "<b>A1. 追加検証</b>: LightGBM(T) / DLinear(T) / NLinear(T) / EnsembleV2（文献モデルの探索）",
                "<b>A2. モデル比較</b>: MLP / LSTM / Transformer / GreyBox / EnsembleV1",
                "<b>A3. 異常検知</b>: 6h先残差の移動平均による合成冷却故障の探索",
            ]
        )
        + "</div><div class=\"col w50\">"
        + "<b>続き</b>"
        + _bullets(
            [
                "<b>A4. 感度・解像度・品質</b>: 計画誤差σ、ETTm解像度補助比較、フォールバック・異常除外の影響",
                "<b>A5. 定義・再現</b>: 指標・検定・容量換算の定義、実行手順、データ出典",
                "<b>A6. 余裕幅スイープ</b>: アラート余裕幅のトレードオフ曲線（評価年で選ばない探索値）",
                "<b>A7. 確率ベースアラート</b>: 分位点上限（q80/q90/q95）による24h警告の改善とコスト選択追試（探索的）",
            ]
        )
        + "<div class=\"callout\"><b>読み方</b>: 本編（スライド2〜12）だけでクライアントへの結論・根拠・限界・推奨が読める構成。付録は機械学習の詳細確認用。探索結果は『主結果と分離』されている。</div>"
        + "</div></div>",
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
