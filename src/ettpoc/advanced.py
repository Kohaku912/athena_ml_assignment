"""Advanced literature-inspired sequence models: TSMixer and PatchTST-style small Transformer.

Evaluated on the primary setting (hourly ETTh1/ETTh2, framing T, 6h/24h, 12 monthly
rolling-origin folds, causal cutoff, quality exclusions, persistence fallback).
Exploratory, not part of the confirmatory Ridge(T) tests.

- TSMixer: all-MLP with alternating time-mixing (per-channel across lookback) and
  feature-mixing (across channels) blocks (Chen et al., KDD 2023).
- PatchTST-style: past window split into patches, linear projection + positional
  encoding + Transformer encoder (Nie et al., ICLR 2023), simplified to a joint
  channel patch encoder for CPU feasibility.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import config as C
from .data import bad_targets_known_at, clean_ot_causal, load_dataset, quality_flags, valid_at
from .evaluation import diebold_mariano, fold_masks, label_cutoff, monthly_folds
from .features import apparent_power_sq, build_dataset

LOOKBACK = 48
PATCH_LEN = 8
PATCH_STRIDE = 4
BATCH = 256
MAX_EPOCHS = 10
PATIENCE = 3
LEARN_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BENCHMARKS = ("Persistence", "SeasonalNaive", "MovingAvg24")


def build_sequence_channels(df: pd.DataFrame, ot_clean: pd.Series) -> np.ndarray:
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


def make_windows(channels: np.ndarray, positions: np.ndarray) -> np.ndarray:
    return np.stack([channels[p - LOOKBACK + 1 : p + 1] for p in positions]).astype(np.float32)


class TSMixerNet(nn.Module):
    def __init__(self, seq_dim: int, static_dim: int, lookback: int = LOOKBACK, n_blocks: int = 2):
        super().__init__()
        self.time_linears = nn.ModuleList([nn.Linear(lookback, lookback) for _ in range(n_blocks)])
        self.feat_linears = nn.ModuleList([nn.Linear(seq_dim, seq_dim) for _ in range(n_blocks)])
        self.norms_t = nn.ModuleList([nn.LayerNorm(seq_dim) for _ in range(n_blocks)])
        self.norms_f = nn.ModuleList([nn.LayerNorm(seq_dim) for _ in range(n_blocks)])
        self.drop = nn.Dropout(0.1)
        self.head = nn.Sequential(nn.Linear(seq_dim + static_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        x = seq  # B, L, C
        for tl, fl, nt, nf in zip(self.time_linears, self.feat_linears, self.norms_t, self.norms_f):
            xt = x.permute(0, 2, 1)
            xt = xt + self.drop(torch.relu(tl(xt)))
            x = nt(xt.permute(0, 2, 1))
            x = x + self.drop(torch.relu(fl(x)))
            x = nf(x)
        last = x[:, -1, :]
        return self.head(torch.cat([last, static], dim=1)).squeeze(1)


class PatchTSTNet(nn.Module):
    def __init__(self, seq_dim: int, static_dim: int, lookback: int = LOOKBACK, d_model: int = 24):
        super().__init__()
        n_patches = (lookback - PATCH_LEN) // PATCH_STRIDE + 1
        self.n_patches = n_patches
        self.proj = nn.Linear(PATCH_LEN * seq_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patches, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=2, dim_feedforward=48, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.head = nn.Sequential(nn.Linear(d_model + static_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        # seq: B, L, C -> patches B, n_patches, PATCH_LEN*C
        B, L, Cdim = seq.shape
        patches = []
        for start in range(0, L - PATCH_LEN + 1, PATCH_STRIDE):
            patches.append(seq[:, start : start + PATCH_LEN, :].reshape(B, PATCH_LEN * Cdim))
        x = torch.stack(patches, dim=1)
        x = self.proj(x) + self.pos[:, : self.n_patches, :]
        h = self.encoder(x).mean(dim=1)
        return self.head(torch.cat([h, static], dim=1)).squeeze(1)


def _call(net, batch):
    return net(*batch)


def train_predict_nn(kind: str, x_fit, y_fit, x_val, y_val, x_test, seed: int = C.SEED) -> np.ndarray:
    torch.manual_seed(seed)

    def to_tensors(x):
        return tuple(torch.tensor(a, dtype=torch.float32) for a in x)

    xf, xv, xt = to_tensors(x_fit), to_tensors(x_val), to_tensors(x_test)
    seq_dim, static_dim = xf[0].shape[2], xf[1].shape[1]
    net = TSMixerNet(seq_dim, static_dim) if kind == "TSMixer" else PatchTSTNet(seq_dim, static_dim)
    yf = torch.tensor(y_fit, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=LEARN_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    n = len(y_fit)
    best, best_state, stale = float("inf"), None, 0
    for _ in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(n)
        for s in range(0, n, BATCH):
            idx = perm[s : s + BATCH]
            batch = tuple(t[idx] for t in xf)
            opt.zero_grad()
            loss = loss_fn(_call(net, batch), yf[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vp = _call(net, xv)
            val_mae = float(torch.mean(torch.abs(vp - yv)))
        if val_mae < best - 1e-4:
            best, best_state, stale = val_mae, copy.deepcopy(net.state_dict()), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        out = _call(net, xt)
    return out.numpy().astype(float)


def run() -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    C.PRED_DIR.mkdir(parents=True, exist_ok=True)
    overall = pd.read_csv(C.TAB_DIR / "results_overall.csv")
    rows, monthly_rows, pred_frames = [], [], []
    models = ("TSMixer", "PatchTST")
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
            store = {m: {"err": [], "pers": [], "fb": []} for m in models}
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
                n_val = max(50, int(0.1 * len(train_idx)))
                val_rows = train_idx[-n_val:]
                val_first_time = meta.index[val_rows[0]]
                fit_rows = train_idx[meta.target_time.iloc[train_idx].to_numpy() <= np.datetime64(val_first_time)]
                val_set = set(val_rows.tolist())
                fit_rows = np.array([i for i in fit_rows if i not in val_set])
                if len(fit_rows) < 200:
                    fit_rows = train_idx[:-n_val]
                fit_mask = np.zeros(len(X), dtype=bool)
                fit_mask[fit_rows] = True
                val_mask = np.zeros(len(X), dtype=bool)
                val_mask[val_rows] = True

                pos_fit, pos_val, pos_test = pos_all[fit_mask], pos_all[val_mask], pos_all[test_mask]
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
                y_test = y.to_numpy()[test_mask]
                m_test = meta[test_mask]
                scored = ~m_test.bad_target.to_numpy()
                ot_true = m_test.ot_true.to_numpy()
                ot_now = m_test.ot_now.to_numpy()
                fb = m_test.input_flagged.to_numpy()
                e_pers = (ot_now - ot_true)[scored]
                fold_label = start.strftime("%Y-%m")
                for m in models:
                    pred = train_predict_nn(m, (seq_fit, st_fit), y.to_numpy()[fit_mask], (seq_val, st_val), y.to_numpy()[val_mask], (seq_test, st_test))
                    delta_pred = np.where(fb, 0.0, pred)
                    ot_pred = ot_now + delta_pred
                    e = (ot_pred - ot_true)[scored]
                    store[m]["err"].append(e)
                    store[m]["pers"].append(e_pers)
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
                print(f"  [advanced] {name} H={h}h {start:%Y-%m}: done", flush=True)
            gbase = overall[(overall.station == name) & (overall.freq == "h") & (overall.horizon_h == h) & (overall.framing == "-") & (overall.model.isin(BENCHMARKS))].sort_values("MAE")
            bs_name, bs_mae = str(gbase.iloc[0]["model"]), float(gbase.iloc[0]["MAE"])
            for m in models:
                err = np.concatenate(store[m]["err"])
                pers = np.concatenate(store[m]["pers"])
                fb = np.concatenate(store[m]["fb"])
                mae = float(np.mean(np.abs(err)))
                try:
                    dm_stat, dm_p = diebold_mariano(err, pers, h=h)
                except ValueError:
                    dm_stat = dm_p = np.nan
                nonfb = ~fb
                rows.append(
                    {
                        "station": name, "freq": "h", "horizon_h": h, "framing": "T", "model": m,
                        "MAE": mae, "RMSE": float(np.sqrt(np.mean(err**2))), "Bias": float(np.mean(err)),
                        "n_scored": len(err), "skill_vs_persistence": 1 - mae / float(np.mean(np.abs(pers))),
                        "skill_vs_best_simple": 1 - mae / bs_mae if bs_mae > 0 else np.nan,
                        "best_simple_model": bs_name, "DM_stat": dm_stat, "DM_p": dm_p,
                        "fallback_share": float(fb.mean()),
                        "skill_excl_fallback": 1 - float(np.mean(np.abs(err[nonfb]))) / float(np.mean(np.abs(pers[nonfb]))) if nonfb.any() else np.nan,
                    }
                )

    adv = pd.DataFrame(rows)
    adv.to_csv(C.TAB_DIR / "results_advanced.csv", index=False)
    pd.DataFrame(monthly_rows).to_csv(C.TAB_DIR / "results_advanced_monthly.csv", index=False)
    pd.concat(pred_frames, ignore_index=True).to_csv(C.PRED_DIR / "hourly_advanced_predictions.csv.gz", index=False, compression="gzip")
    print(f"[advanced] rows={len(adv)}, elapsed={time.time()-t0:.1f}s")
    print(adv.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
