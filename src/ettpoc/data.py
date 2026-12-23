"""Data loading, provenance checks and data-quality flags for ETT.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

UPSTREAM_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{name}.csv"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_dataset(name: str) -> Path:
    """Return local CSV path, downloading the unmodified upstream file if absent (SHA verified)."""
    path = C.DATA_DIR / f"{name}.csv"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = UPSTREAM_URL.format(name=name)
    last_err = None
    for attempt in range(1, 4):
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
        os.close(fd)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                Path(tmp).write_bytes(r.read())
            if sha256(Path(tmp)) != C.SHA256[name]:
                raise ValueError(f"{name}: downloaded file SHA-256 mismatch")
            os.replace(tmp, path)
            return path
        except Exception as err:  # noqa: BLE001 - bounded retry on network errors
            last_err = err
            if attempt < 3:
                time.sleep(2 * attempt)
        finally:
            Path(tmp).unlink(missing_ok=True)
    raise RuntimeError(f"could not download {name} from {url}: {last_err}")


def load_dataset(name: str, verify: bool = True) -> pd.DataFrame:
    """Load one ETT CSV indexed by timestamp; fail loudly on gaps/duplicates.

    If data/<name>.csv is missing, it is fetched from upstream and checked against
    the recorded SHA-256 (the file is unmodified, CC BY-ND 4.0).
    """
    meta = C.DATASETS[name]
    path = ensure_dataset(name)
    if verify and sha256(path) != C.SHA256[name]:
        raise ValueError(f"{name}: SHA-256 mismatch for {path}")
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    expected = pd.Timedelta(minutes=15) if meta["freq"] == "15min" else pd.Timedelta(hours=1)
    steps = df.index.to_series().diff().dropna()
    if not df.index.is_unique or (steps != expected).any():
        raise ValueError(f"{name}: expected a gap-free {expected} index")
    return df


def run_length(s: pd.Series) -> pd.Series:
    """Number of consecutive identical values ending at each timestamp (causal)."""
    groups = (s != s.shift()).cumsum()
    return s.groupby(groups).cumcount() + 1


def total_run_length(s: pd.Series) -> pd.Series:
    """Length of the whole constant run each timestamp belongs to (retrospective)."""
    groups = (s != s.shift()).cumsum()
    return s.groupby(groups).transform("size")


def _implausible_constant(s: pd.Series, run: pd.Series, limit: int) -> pd.Series:
    """A long constant run is a stuck sensor, except exact zeros on useless (reactive) channels."""
    plausible_zero = (s == 0) & (s.name not in C.USEFUL_LOADS)
    return (run >= limit) & ~plausible_zero


def quality_flags(df: pd.DataFrame, spm: int) -> pd.DataFrame:
    """Boolean quality flags per timestamp (retrospective and causal).
    """
    f = pd.DataFrame(index=df.index)
    stuck_limit = C.STUCK_LOAD_HOURS * spm
    ot_limit = C.STUCK_OT_HOURS * spm
    flat_limit = C.FLAT_ALL_HOURS * spm

    for c in C.LOAD_COLS:
        f[f"stuck_{c}"] = _implausible_constant(
            df[c], total_run_length(df[c]), stuck_limit
        )
    f["load_stuck"] = f[[f"stuck_{c}" for c in C.LOAD_COLS]].any(axis=1)

    f["ot_stuck"] = total_run_length(df[C.TARGET]) >= ot_limit
    local_median = df[C.TARGET].rolling(5, center=True, min_periods=3).median()
    f["ot_spike"] = (df[C.TARGET] - local_median).abs() > C.SPIKE_DEG
    f["all_channels_flat"] = pd.concat(
        [total_run_length(df[c]) >= flat_limit for c in df.columns], axis=1
    ).all(axis=1)
    f["bad_target"] = f["ot_stuck"] | f["ot_spike"] | f["all_channels_flat"]

    # Causal variants: computable using data up to the current timestamp only.
    causal = pd.concat(
        [
            _implausible_constant(df[c], run_length(df[c]), stuck_limit)
            for c in C.LOAD_COLS
        ],
        axis=1,
    )
    f["load_stuck_causal"] = causal.any(axis=1)
    f["ot_stuck_causal"] = run_length(df[C.TARGET]) >= ot_limit
    return f


def bad_targets_known_at(df: pd.DataFrame, cutoff: pd.Timestamp, spm: int) -> pd.Series:
    """Retrospective bad_target as it could be computed at `cutoff` (data up to it only)."""
    return quality_flags(df[df.index <= cutoff], spm).bad_target


def valid_at(bad: pd.Series, times) -> np.ndarray:
    """Whether the reading at each of `times` is valid per `bad`; unseen times are invalid."""
    return ~bad.reindex(pd.DatetimeIndex(times), fill_value=True).to_numpy(dtype=bool)


def clean_ot_causal(ot: pd.Series) -> pd.Series:
    """Replace single-point OT glitches using only past accepted readings.
    """
    values = ot.to_numpy(dtype=float)
    accepted = values.copy()
    for i in range(6, len(values)):
        ref = np.median(accepted[i - 6 : i])
        previous_rejected = accepted[i - 1] != values[i - 1]
        confirmed = previous_rejected and abs(values[i] - values[i - 1]) < C.SPIKE_DEG / 2
        if abs(values[i] - ref) > C.SPIKE_DEG and not confirmed:
            accepted[i] = accepted[i - 1]
    return pd.Series(accepted, index=ot.index, name="OT_clean")
