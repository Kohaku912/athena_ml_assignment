"""Feature, target and causal-leakage tests."""

import numpy as np
import pandas as pd

from ettpoc import config as C
from ettpoc.data import clean_ot_causal, quality_flags
from ettpoc.features import build_dataset, build_features


def scramble_after(df: pd.DataFrame, cut: pd.Timestamp) -> pd.DataFrame:
    out = df.copy()
    future = out.index > cut
    rng = np.random.default_rng(1)
    out.loc[future] = rng.normal(50, 20, (future.sum(), out.shape[1]))
    return out


def test_features_ignore_data_after_their_information_set(hourly_df):
    h = 24
    cut = hourly_df.index[24 * 20]
    issue_times = hourly_df.index[hourly_df.index <= cut - pd.Timedelta(hours=h)]
    for framing in C.FRAMINGS:
        h_step = h * (4 if framing == "P" else 1)
        # For P use a coarser frequency-free check: only hourly is used here.
        if framing == "P":
            original = build_features(hourly_df, hourly_df.OT, 1, framing, h).loc[issue_times]
            scrambled = build_features(
                scramble_after(hourly_df, cut), scramble_after(hourly_df, cut).OT, 1, framing, h
            ).loc[issue_times]
        else:
            original = build_features(hourly_df, hourly_df.OT, 1, framing, h).loc[issue_times]
            scrambled = build_features(
                scramble_after(hourly_df, cut), scramble_after(hourly_df, cut).OT, 1, framing, h
            ).loc[issue_times]
        assert len(original) > 200
        pd.testing.assert_frame_equal(original, scrambled)


def test_causal_cleaning_ignores_future(hourly_df):
    cut = hourly_df.index[24 * 10]
    df = hourly_df.copy()
    scrambled = scramble_after(df, cut)
    pd.testing.assert_series_equal(
        clean_ot_causal(df.OT)[: cut], clean_ot_causal(scrambled.OT)[: cut]
    )


def test_sequence_channels_are_causal(hourly_df):
    from ettpoc.extended import build_sequence_channels

    cut = hourly_df.index[24 * 15]
    scrambled = scramble_after(hourly_df, cut)
    pos = int(np.where(hourly_df.index == cut)[0][0])
    c1 = build_sequence_channels(hourly_df, clean_ot_causal(hourly_df.OT))
    c2 = build_sequence_channels(scrambled, clean_ot_causal(scrambled.OT))
    np.testing.assert_allclose(c1[: pos + 1], c2[: pos + 1])
    assert not np.allclose(c1[pos + 1 :], c2[pos + 1 :])


def test_target_is_future_change_and_seasonal_anchor(hourly_df):
    df = hourly_df
    flags = quality_flags(df, 1)
    X, y, meta = build_dataset(df, df.OT, flags, 1, "B", 24)
    t = X.index[100]
    assert y[t] == pytest_approx(df.OT[t + pd.Timedelta(hours=24)] - df.OT[t])
    assert meta.loc[t, "ot_seasonal"] == pytest_approx(df.OT[t])  # T-24h == t

    X6, y6, meta6 = build_dataset(df, df.OT, flags, 1, "B", 6)
    t6 = X6.index[100]
    assert meta6.loc[t6, "ot_seasonal"] == pytest_approx(df.OT[t6 - pd.Timedelta(hours=18)])


def test_15min_horizon_conversion():
    from ettpoc import config as C

    assert C.horizon_steps(6, 4) == 24
    assert C.horizon_steps(24, 4) == 96
    assert C.step_delta("ETTm1", 24) == pd.Timedelta(hours=6)
    assert C.step_delta("ETTh1", 24) == pd.Timedelta(hours=24)


def pytest_approx(v):
    import pytest

    return pytest.approx(v)
