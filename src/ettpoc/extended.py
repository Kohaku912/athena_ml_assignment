"""Extended models: MLP, LSTM, small Transformer, grey-box thermal model and equal-weight ensemble.

All models are evaluated on the pre-specified primary setting: hourly stations,
framing T (load at target time T allowed by the brief), horizons 6 h and 24 h,
12 monthly rolling-origin folds with the same causal training cutoff, quality
exclusions and persistence fallback as the main experiment. These model
comparisons are exploratory (not part of the confirmatory Holm family).
"""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from . import config as C
from .data import bad_targets_known_at, clean_ot_causal, load_dataset, quality_flags, valid_at
from .evaluation import diebold_mariano, fold_masks, label_cutoff, monthly_folds
from .features import apparent_power_sq, build_dataset

LOOKBACK = 48
BATCH = 256
MAX_EPOCHS = 10
PATIENCE = 3
LEARN_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BENCHMARKS = ("Persistence", "SeasonalNaive", "MovingAvg24")


def build_sequence_channels(df: pd.DataFrame, ot_clean: pd.Series) -> np.ndarray:
    """Raw per-timestamp channels used by the sequence models (causal construction)."""
    hours = df.index.hour.to_numpy(dtype=float)
    angle = 2 * np.pi * hours / 24.0
    return np.column_stack(
        [
            ot_clean.to_numpy(dtype=float),
            apparent_power_sq(df).to_numpy(dtype=float),
            df[C.LOAD_COLS].to_numpy(dtype=float),
            np.sin(angle),
            np.cos(angle),
        ]
    )


def make_windows(channels: np.ndarray, positions: np.ndarray, lookback: int = LOOKBACK) -> np.ndarray:
    """Past windows ending at each issue position."""
    return np.stack([channels[p - lookback + 1 : p + 1] for p in positions]).astype(np.float32)


class MLPNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


class LSTMNet(nn.Module):
    def __init__(self, seq_dim: int, static_dim: int, hidden: int = 24):
        super().__init__()
        self.lstm = nn.LSTM(seq_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + static_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        _, (h, _) = self.lstm(seq)
        return self.head(torch.cat([h[-1], static], dim=1)).squeeze(1)


class TransformerNet(nn.Module):
    def __init__(self, seq_dim: int, static_dim: int, d_model: int = 24, lookback: int = LOOKBACK):
        super().__init__()
        self.proj = nn.Linear(seq_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, lookback, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=2, dim_feedforward=48, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Sequential(nn.Linear(d_model + static_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        x = self.proj(seq) + self.pos[:, : seq.shape[1], :]
        h = self.encoder(x).mean(dim=1)
        return self.head(torch.cat([h, static], dim=1)).squeeze(1)


def _call_net(net, batch):
    if isinstance(batch, tuple):
        return net(*batch)
    return net(batch)


def train_predict_nn(
    kind: str,
    x_fit,
    y_fit: np.ndarray,
    x_val,
    y_val: np.ndarray,
    x_test,
    seed: int = C.SEED,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> np.ndarray:
    """Train a small PyTorch regressor with chronological early stopping on validation MAE."""
    torch.manual_seed(seed)
    def to_tensors(x):
        if isinstance(x, tuple):
            return tuple(torch.tensor(a, dtype=torch.float32) for a in x)
        return torch.tensor(x, dtype=torch.float32)

    xf = to_tensors(x_fit)
    xv = to_tensors(x_val)
    xt = to_tensors(x_test)
    if kind == "MLP":
        net = MLPNet(xf.shape[1])
    elif kind == "LSTM":
        net = LSTMNet(xf[0].shape[2], xf[1].shape[1])
    elif kind == "Transformer":
        net = TransformerNet(xf[0].shape[2], xf[1].shape[1])
    else:
        raise ValueError(kind)
    yf = torch.tensor(y_fit, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=LEARN_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    n = len(y_fit)
    best = float("inf")
    best_state = None
    stale = 0
    for _ in range(max_epochs):
        net.train()
        perm = torch.randperm(n)
        for start in range(0, n, BATCH):
            idx = perm[start : start + BATCH]
            batch = tuple(t[idx] for t in xf) if isinstance(xf, tuple) else xf[idx]
            opt.zero_grad()
            pred = _call_net(net, batch)
            loss = loss_fn(pred, yf[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vp = _call_net(net, xv)
            val_mae = float(torch.mean(torch.abs(vp - yv)))
        if val_mae < best - 1e-4:
            best = val_mae
            best_state = copy.deepcopy(net.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = _call_net(net, xt)
    return out.numpy().astype(float)


def fit_greybox(
    X: pd.DataFrame,
    meta: pd.DataFrame,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    horizon_h: int,
) -> np.ndarray:
    """First-order top-oil thermal model (IEC-60076-7-like) with learned tau and ridge drivers.

    theta(T) = a^H theta(t) + (1 - a^H) * theta_ult(T),  theta_ult = b0 + b1*s2_T + calendar_T.
    tau is chosen on the chronological validation tail of the training window.
    """
    a_try = np.exp(-1.0 / np.array([1, 2, 3, 4, 6, 9, 12, 18, 24, 36, 48], dtype=float))
    cal_cols = [c for c in X.columns if c.startswith(("tod", "doy", "weekend"))]
    static = X[["s2_T"] + cal_cols].to_numpy(dtype=float)
    ot_now = meta["ot_now"].to_numpy(dtype=float)
    ot_true = meta["ot_true"].to_numpy(dtype=float)
    tr = train_mask
    va = val_mask

    def design(a):
        w = 1.0 - a**horizon_h
        return np.column_stack([np.full(len(X), w), static * w])

    best_tau_loss, best_a = np.inf, None
    for a in a_try:
        D = design(a)
        z = ot_true - (a**horizon_h) * ot_now
        model = Ridge(alpha=1e-3, fit_intercept=False).fit(D[tr], z[tr])
        pred = (a**horizon_h) * ot_now[va] + D[va] @ model.coef_
        loss = float(np.mean((pred - ot_true[va]) ** 2))
        if loss < best_tau_loss:
            best_tau_loss, best_a = loss, a
    D = design(best_a)
    all_train = tr | va
    z = ot_true - (best_a**horizon_h) * ot_now
    model = Ridge(alpha=1e-3, fit_intercept=False).fit(D[all_train], z[all_train])
    pred_ot = (best_a**horizon_h) * ot_now[test_mask] + D[test_mask] @ model.coef_
    return pred_ot - ot_now[test_mask]


def run() -> None:
    torch.set_num_threads(4)
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pred_path = C.PRED_DIR / "hourly_main_predictions.csv.gz"
    existing = pd.read_csv(pred_path)
    existing["issue_time"] = pd.to_datetime(existing["issue_time"])

    extended_rows: list[dict] = []
    monthly_rows: list[dict] = []
    pred_frames: list[pd.DataFrame] = []
    new_models = ("MLP", "LSTM", "Transformer", "GreyBox", "Ensemble")

    for name in C.HOURLY:
        df = load_dataset(name)
        flags = quality_flags(df, 1)
        ot_clean = clean_ot_causal(df[C.TARGET])
        channels = build_sequence_channels(df, ot_clean)
        for h in C.MAIN_HORIZONS:
            delta = C.step_delta(name, h)
            X, y, meta = build_dataset(df, ot_clean, flags, 1, "T", h)
            pos_all = df.index.get_indexer(X.index)
            static_cols = [c for c in X.columns if c.startswith(("tod", "doy", "weekend"))] + [
                c + "_T" for c in C.LOAD_COLS
            ] + ["s2_T"]
            static_all = X[static_cols].to_numpy(dtype=float)
            # Accumulators pooled across folds.
            store: dict[str, dict[str, list[np.ndarray]]] = {
                m: {"err": [], "pers": [], "ot_true": [], "ot_pred": [], "fb": [], "min0": []} for m in new_models
            }
            for start, end in monthly_folds():
                cutoff = label_cutoff(start, delta)
                bad_known = bad_targets_known_at(df, cutoff, 1)
                available, test = fold_masks(meta.target_time, start, end, delta)
                label_ok = valid_at(bad_known, meta.target_time)
                train_mask = available.to_numpy() & label_ok & (~meta.input_flagged.to_numpy())
                test_mask = test.to_numpy()
                if test_mask.sum() == 0 or train_mask.sum() < 300:
                    continue
                train_idx = np.flatnonzero(train_mask)
                # chronological validation: last 10% of training rows (by issue time)
                n_val = max(50, int(0.1 * len(train_idx)))
                val_rows = train_idx[-n_val:]
                val_first_time = meta.index[val_rows[0]]
                fit_rows = train_idx[meta.target_time.iloc[train_idx].to_numpy() <= np.datetime64(val_first_time)]
                # guard: fit must not overlap validation rows
                fit_rows = np.array([i for i in fit_rows if i not in set(val_rows)])
                if len(fit_rows) < 200:
                    fit_rows = train_idx[: -n_val]
                val_mask = np.zeros(len(X), dtype=bool); val_mask[val_rows] = True
                fit_mask = np.zeros(len(X), dtype=bool); fit_mask[fit_rows] = True
                tr_mask_all = fit_mask | val_mask

                y_test = y.to_numpy()[test_mask]
                m_test = meta[test_mask]
                scored = ~m_test.bad_target.to_numpy()
                ot_true = m_test.ot_true.to_numpy()
                ot_now = m_test.ot_now.to_numpy()
                fb = m_test.input_flagged.to_numpy()
                pers_err = (ot_now - ot_true)[scored]
                e_pers = pers_err

                # ---- MLP on hand-crafted features ----
                mu = np.nanmean(X.to_numpy()[fit_mask], axis=0)
                sd = np.nanstd(X.to_numpy()[fit_mask], axis=0) + 1e-8
                Xs = (X.to_numpy() - mu) / sd
                pred_mlp = train_predict_nn("MLP", Xs[fit_mask], y.to_numpy()[fit_mask], Xs[val_mask], y.to_numpy()[val_mask], Xs[test_mask], seed=C.SEED)
                # ---- sequence models ----
                pos_fit, pos_val, pos_test = pos_all[fit_mask], pos_all[val_mask], pos_all[test_mask]
                if len(pos_fit) < 100 or len(pos_test) == 0:
                    pred_lstm = pred_trf = np.full(test_mask.sum(), np.nan)
                else:
                    win_fit = make_windows(channels, pos_fit)
                    mu_w = win_fit.mean(axis=(0, 1), keepdims=True)
                    sd_w = win_fit.std(axis=(0, 1), keepdims=True) + 1e-6
                    seq_fit = (win_fit - mu_w) / sd_w
                    seq_val = (make_windows(channels, pos_val) - mu_w) / sd_w
                    seq_test = (make_windows(channels, pos_test) - mu_w) / sd_w
                    mu_s = static_all[fit_mask].mean(axis=0)
                    sd_s = static_all[fit_mask].std(axis=0) + 1e-8
                    st_fit = (static_all[fit_mask] - mu_s) / sd_s
                    st_val = (static_all[val_mask] - mu_s) / sd_s
                    st_test = (static_all[test_mask] - mu_s) / sd_s
                    pred_lstm = train_predict_nn("LSTM", (seq_fit, st_fit), y.to_numpy()[fit_mask], (seq_val, st_val), y.to_numpy()[val_mask], (seq_test, st_test), seed=C.SEED)
                    pred_trf = train_predict_nn("Transformer", (seq_fit, st_fit), y.to_numpy()[fit_mask], (seq_val, st_val), y.to_numpy()[val_mask], (seq_test, st_test), seed=C.SEED)
                # ---- grey-box (fit on fit rows, tau chosen on val rows, refit on fit+val) ----
                pred_gb = fit_greybox(X, meta, fit_mask, val_mask, test_mask, h)
                preds_fold = {"MLP": pred_mlp, "LSTM": pred_lstm, "Transformer": pred_trf, "GreyBox": pred_gb}
                # fallback where input is flagged as stuck
                for m in list(preds_fold):
                    preds_fold[m] = np.where(fb, 0.0, preds_fold[m])

                # ---- ensemble with Ridge/GBM (T) saved by experiment ----
                base_cols = {}
                for bm in ("Ridge", "GBM"):
                    d = existing[
                        (existing.station == name) & (existing.horizon_h == h)
                        & (existing.framing == "T") & (existing.model == bm)
                        & (existing.fold == start.strftime("%Y-%m"))
                    ].set_index("issue_time")
                    if len(d):
                        aligned = d["ot_pred"].reindex(m_test.index)
                        base_cols[bm] = (aligned.to_numpy() - ot_now)
                deltas_for_ens = [v for v in base_cols.values() if np.isfinite(v).all()] + [preds_fold[m] for m in ("MLP", "LSTM", "Transformer", "GreyBox") if np.isfinite(preds_fold[m]).all()]
                if len(deltas_for_ens) >= 2:
                    preds_fold["Ensemble"] = np.where(fb, 0.0, np.mean(np.vstack(deltas_for_ens), axis=0))
                else:
                    preds_fold["Ensemble"] = np.full(test_mask.sum(), np.nan)

                fold_label = start.strftime("%Y-%m")
                for m in new_models:
                    delta_pred = preds_fold[m]
                    ot_pred = ot_now + delta_pred
                    e = (ot_pred - ot_true)[scored]
                    ma = float(np.mean(np.abs(e))) if len(e) else np.nan
                    for key, val_arr in (("err", e), ("pers", e_pers), ("ot_true", ot_true[scored]), ("ot_pred", ot_pred[scored]), ("fb", fb[scored]), ("min0", (m_test.target_time.dt.minute.to_numpy() == 0)[scored])):
                        store[m][key].append(val_arr)
                    monthly_rows.append(
                        {"station": name, "horizon_h": h, "framing": "T", "model": m, "fold": fold_label, "MAE": ma, "n_scored": int(scored.sum())}
                    )
                    pf = pd.DataFrame(
                        {
                            "station": name, "horizon_h": h, "framing": "T", "model": m, "fold": fold_label,
                            "issue_time": m_test.index, "target_time": m_test.target_time.to_numpy(),
                            "ot_now": ot_now, "ot_true": ot_true, "ot_pred": ot_pred,
                            "bad_target": m_test.bad_target.to_numpy(), "input_flagged": fb,
                        }
                    )
                    pred_frames.append(pf)
                print(f"  [extended] {name} H={h}h {start:%Y-%m}: done", flush=True)

            # summarize pooled for this station/horizon
            overall = pd.read_csv(C.TAB_DIR / "results_overall.csv")
            hot_rows = overall[(overall.station == name) & (overall.freq == "h") & (overall.horizon_h == h) & (overall.framing == "-") & (overall.model == "Persistence")]
            best_simple_name, best_simple_mae = None, np.nan
            gbase = overall[(overall.station == name) & (overall.freq == "h") & (overall.horizon_h == h) & (overall.framing == "-") & (overall.model.isin(BENCHMARKS))].sort_values("MAE")
            if len(gbase):
                best_simple_name, best_simple_mae = str(gbase.iloc[0]["model"]), float(gbase.iloc[0]["MAE"])
            pers_mae = float(gbase[gbase.model == "Persistence"].iloc[0]["MAE"]) if len(gbase[gbase.model == "Persistence"]) else np.nan
            for m in new_models:
                st = store[m]
                if not st["err"]:
                    continue
                err = np.concatenate(st["err"])
                pers = np.concatenate(st["pers"])
                ot_true = np.concatenate(st["ot_true"])
                ot_pred = np.concatenate(st["ot_pred"])
                fb = np.concatenate(st["fb"])
                mae = float(np.mean(np.abs(err)))
                try:
                    dm_stat, dm_p = diebold_mariano(err, pers, h=h)
                except ValueError:
                    dm_stat = dm_p = np.nan
                nonfb = ~fb
                skill_fb = 1 - float(np.mean(np.abs(err[nonfb]))) / float(np.mean(np.abs(pers[nonfb]))) if nonfb.any() else np.nan
                extended_rows.append(
                    {
                        "station": name,
                        "freq": "h",
                        "horizon_h": h,
                        "framing": "T",
                        "model": m,
                        "MAE": mae,
                        "RMSE": float(np.sqrt(np.mean(err**2))),
                        "Bias": float(np.mean(err)),
                        "n_scored": len(err),
                        "skill_vs_persistence": 1 - mae / float(np.mean(np.abs(pers))) if len(pers) else np.nan,
                        "skill_vs_best_simple": 1 - mae / best_simple_mae if best_simple_mae and best_simple_mae > 0 else np.nan,
                        "best_simple_model": best_simple_name,
                        "DM_stat": dm_stat,
                        "DM_p": dm_p,
                        "fallback_share": float(fb.mean()),
                        "skill_excl_fallback": skill_fb,
                    }
                )

    ext = pd.DataFrame(extended_rows)
    ext.to_csv(C.TAB_DIR / "results_extended.csv", index=False)
    pd.DataFrame(monthly_rows).to_csv(C.TAB_DIR / "results_extended_monthly.csv", index=False)
    if pred_frames:
        pd.concat(pred_frames, ignore_index=True).to_csv(
            C.PRED_DIR / "hourly_extended_predictions.csv.gz", index=False, compression="gzip"
        )
    print(f"[extended] rows={len(ext)}, elapsed={time.time()-t0:.1f}s")
    print(ext.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
