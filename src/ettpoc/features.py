"""Feature construction for information sets B, T and P.

- B (strict): measurements up to issue time t plus calendar of target time T.
- T (brief allowance): B plus the measured load at T (treated as the plan value).
- P (extension): B plus the load profile over (t, T] interpreted as a day-ahead plan.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

S2_HALFLIVES_H = (3, 12, 48)


def apparent_power_sq(df: pd.DataFrame) -> pd.Series:
    """Proxy for current^2 on the HV side: useful^2 + useless^2."""
    return df["HUFL"] ** 2 + df["HULL"] ** 2


def cyclic(values: np.ndarray, period: float, name: str, harmonic: int = 1) -> dict:
    angle = 2 * np.pi * harmonic * values / period
    suffix = "" if harmonic == 1 else str(harmonic)
    return {f"{name}{suffix}_sin": np.sin(angle), f"{name}{suffix}_cos": np.cos(angle)}


def step_of_day(index: pd.DatetimeIndex, spm: int) -> np.ndarray:
    minutes = index.hour.to_numpy() * 60 + index.minute.to_numpy()
    return (minutes // (60 // spm)).astype(float)


def calendar(index: pd.DatetimeIndex, spm: int) -> pd.DataFrame:
    """Calendar features known in advance for any timestamp."""
    tod = step_of_day(index, spm)
    day_steps = 24 * spm
    return pd.DataFrame(
        {
            **cyclic(tod, day_steps, "tod"),
            **cyclic(tod, day_steps, "tod", harmonic=2),
            **cyclic(index.day_of_year.to_numpy(), 365.25, "doy"),
            "weekend": (index.day_of_week >= 5).astype(float),
        },
        index=index,
    )


def noisy_loads(df: pd.DataFrame, sigma: float, seed: int, spm: int) -> pd.DataFrame:
    """Simulate an imperfect load plan: day bias plus per-step noise, each ~sigma."""
    if sigma <= 0:
        return df[C.LOAD_COLS]
    rng = np.random.default_rng(seed)
    days = df.index.normalize()
    day_bias = (
        pd.Series(rng.normal(0, sigma, days.nunique()), index=days.unique())
        .reindex(days)
        .to_numpy()
    )
    noise = rng.normal(0, sigma, len(df))
    factor = 1 + (day_bias + noise) / np.sqrt(2)
    return df[C.LOAD_COLS].mul(factor, axis=0)


def ewm_alpha(halflife_steps: float) -> float:
    return 1 - 0.5 ** (1 / halflife_steps)


def build_features(
    df: pd.DataFrame,
    ot_clean: pd.Series,
    spm: int,
    framing: str,
    h_steps: int,
    load_sigma: float = 0.0,
    seed: int = C.SEED,
) -> pd.DataFrame:
    """Features at every issue time t whose inputs are available (no label needed).
    """
    if framing not in C.FRAMINGS:
        raise ValueError(f"unknown framing {framing!r}")
    step = pd.Timedelta(minutes=15) if spm == 4 else pd.Timedelta(hours=1)
    day = 24 * spm
    week = 168 * spm
    ot = ot_clean
    X = pd.DataFrame(index=df.index)

    # --- OT history (known at t) ---
    X["ot_now"] = ot
    for hours in (1, 2, 3, 6, 12, 24, 48, 168):
        k = hours * spm
        X[f"ot_diff_{hours}h"] = ot - ot.shift(k)
    X["ot_dev_mean24"] = ot.rolling(day).mean() - ot
    X["ot_dev_mean168"] = ot.rolling(week).mean() - ot
    X["ot_std24"] = ot.rolling(day).std()
    X["ot_range24"] = ot.rolling(day).max() - ot.rolling(day).min()

    # --- load history (known at t; always clean measured data) ---
    s2 = apparent_power_sq(df)
    for c in C.LOAD_COLS:
        X[f"{c}_now"] = df[c]
    X["s2_now"] = s2
    for hl_h in S2_HALFLIVES_H:
        X[f"s2_ewm{hl_h}_now"] = s2.ewm(halflife=hl_h * spm, adjust=False).mean()
    X["s2_diff_24h"] = s2 - s2.shift(day)
    X["s2_mean24"] = s2.rolling(day).mean()
    X["s2_max24"] = s2.rolling(day).max()

    # --- calendar of target time T (deterministic) ---
    cal_T = calendar(df.index + h_steps * step, spm).add_suffix("_T")
    cal_T.index = df.index
    X = X.join(cal_T)

    # --- planned loads at T / over (t, T] ---
    if framing in ("T", "P"):
        plan = noisy_loads(df, load_sigma, seed, spm)
        s2p = apparent_power_sq(plan)
        for c in C.LOAD_COLS:
            X[f"{c}_T"] = plan[c].shift(-h_steps)
        X["s2_T"] = s2p.shift(-h_steps)
        if framing == "P":
            X["s2_plan_mean"] = s2p.rolling(h_steps).mean().shift(-h_steps)
            X["s2_plan_max"] = s2p.rolling(h_steps).max().shift(-h_steps)
            for hl_h in S2_HALFLIVES_H:
                a = ewm_alpha(hl_h * spm)
                advance = sum(
                    a * (1 - a) ** (h_steps - j) * s2p.shift(-j)
                    for j in range(1, h_steps + 1)
                )
                now_col = f"s2_ewm{hl_h}_now"
                X[f"s2_ewm{hl_h}_T"] = (1 - a) ** h_steps * X[now_col] + advance
                X[f"s2_ewm{hl_h}_change"] = X[f"s2_ewm{hl_h}_T"] - X[now_col]
    return X


def build_dataset(
    df: pd.DataFrame,
    ot_clean: pd.Series,
    flags: pd.DataFrame,
    spm: int,
    framing: str,
    h_steps: int,
    load_sigma: float = 0.0,
    seed: int = C.SEED,
):
    """Return (X, y, meta) aligned on issue time t for rows with a known label.
    """
    step = pd.Timedelta(minutes=15) if spm == 4 else pd.Timedelta(hours=1)
    day = 24 * spm
    X = build_features(df, ot_clean, spm, framing, h_steps, load_sigma, seed)
    meta = pd.DataFrame(index=df.index)
    meta["target_time"] = df.index + h_steps * step
    meta["ot_now"] = ot_clean
    meta["ot_true"] = df[C.TARGET].shift(-h_steps)
    meta["bad_target"] = flags.bad_target.shift(-h_steps, fill_value=True)
    # Seasonal naive: OT(T) = OT(T - 24h). For T = t + h, source is t + h - day.
    meta["ot_seasonal"] = ot_clean.shift(day - h_steps)
    meta["ot_ma24"] = ot_clean.rolling(day).mean()
    stuck_now = flags.load_stuck_causal | flags.ot_stuck_causal
    if framing == "B":
        meta["input_flagged"] = stuck_now
    else:
        stuck_T = stuck_now.shift(-h_steps, fill_value=True)
        meta["input_flagged"] = stuck_now | stuck_T
    y = (meta.ot_true - meta.ot_now).rename("d_ot")
    valid = X.notna().all(axis=1) & y.notna() & meta.ot_now.notna()
    return X[valid], y[valid], meta[valid]
