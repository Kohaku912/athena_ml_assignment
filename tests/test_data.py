"""Data-quality flags and provenance tests."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from ettpoc import config as C
from ettpoc.data import load_dataset, quality_flags


def test_data_files_match_recorded_hashes():
    files = [name for name in C.SHA256 if (C.DATA_DIR / f"{name}.csv").exists()]
    if not files:
        pytest.skip("ETT data/ not present (distributed separately; load_dataset downloads on demand)")
    for name in files:
        p = C.DATA_DIR / f"{name}.csv"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == C.SHA256[name]


def test_quality_flags_detect_frozen_day_and_stuck_sensor(hourly_df):
    df = hourly_df.copy()
    idx = df.index
    # Freeze a full 24 h day on all channels.
    day = df.index.normalize() == df.index[0].normalize() + pd.Timedelta(days=10)
    df.loc[day] = df.loc[day].iloc[0].to_numpy()
    # Stick one useful load channel for 30 h (nonzero value).
    start = 24 * 20
    df.iloc[start : start + 30, df.columns.get_loc("HUFL")] = 12.345
    flags = quality_flags(df, 1)
    assert flags.loc[day, "all_channels_flat"].all()
    assert flags.loc[day, "bad_target"].all()
    assert flags.iloc[start + 29]["stuck_HUFL"]
    assert not flags.iloc[start - 1]["stuck_HUFL"]
    assert flags.load_stuck_causal.iloc[start + 29]


def test_zero_reactive_load_is_not_flagged_as_stuck(hourly_df):
    df = hourly_df.copy()
    df.iloc[24 * 10 : 24 * 12, df.columns.get_loc("HULL")] = 0.0
    flags = quality_flags(df, 1)
    assert not flags["stuck_HULL"].iloc[24 * 10 : 24 * 12].any()


def test_real_data_has_expected_quality_artifacts():
    if not (C.DATA_DIR / "ETTh1.csv").exists():
        pytest.skip("ETT data/ not present (distributed separately)")
    df = load_dataset("ETTh1")
    flags = quality_flags(df, 1)
    # The 14 month-end 31st days are frozen on every channel.
    frozen_dates = 0
    for date, g in df.groupby(df.index.date):
        if date.day == 31 and (g.nunique() <= 1).all():
            frozen_dates += 1
    assert frozen_dates == 14
    assert flags.all_channels_flat.sum() >= 14 * 24
    df2 = load_dataset("ETTh2")
    flags2 = quality_flags(df2, 1)
    assert flags2.load_stuck.sum() > 1000  # long stuck load channels
