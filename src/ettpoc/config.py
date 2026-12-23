"""Project-wide constants for the ETT oil-temperature PoC.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
PRED_DIR = OUT_DIR / "predictions"
SLIDE_DIR = ROOT / "slides"

# Dataset registry: name -> (frequency, steps per hour, steps per day)
DATASETS = {
    "ETTh1": {"freq": "h", "spm": 1, "kind": "hourly"},
    "ETTh2": {"freq": "h", "spm": 1, "kind": "hourly"},
    "ETTm1": {"freq": "15min", "spm": 4, "kind": "15min"},
    "ETTm2": {"freq": "15min", "spm": 4, "kind": "15min"},
}
HOURLY = ["ETTh1", "ETTh2"]
FIFTEEN = ["ETTm1", "ETTm2"]
ALL_DATA = HOURLY + FIFTEEN

LOAD_COLS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL"]
USEFUL_LOADS = ("HUFL", "MUFL", "LUFL")
TARGET = "OT"

# SHA-256 of the supplied CSVs (provenance; verified in tests and EDA).
SHA256 = {
    "ETTh1": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
    "ETTh2": "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
    "ETTm1": "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e",
    "ETTm2": "db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd",
}

# Chronology (all timestamps are target times unless stated otherwise).
EVAL_START = pd.Timestamp("2017-07-01")
EVAL_END = pd.Timestamp("2018-06-27")  # exclusive
TUNE_VAL_START = pd.Timestamp("2017-03-01")
CAL_DAYS = 60

# Horizon schedules (in hours ahead, converted to steps by the data frequency).
HORIZONS_HOURLY = (1, 3, 6, 12, 24)
HORIZONS_15MIN = (6, 24)  # 6 h = 24 steps, 24 h = 96 steps
MAIN_HORIZONS = (6, 24)
FRAMINGS = ("B", "T", "P")
NOISE_SIGMAS = (0.05, 0.10, 0.20)
NOISE_SEEDS = (42, 43, 44)

# Data-quality rules (hours).
STUCK_LOAD_HOURS = 24
STUCK_OT_HOURS = 12
FLAT_ALL_HOURS = 12
SPIKE_DEG = 6.0

# Alerts: proxy alarm level = this quantile of development-period OT.
ALERT_QUANTILE = 0.95
ALERT_MARGINS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
ALERT_MERGE_GAP_H = 24
ALERT_TOLERANCE_H = 6
ALERT_USEFUL_LEAD_H = 12

INTERVAL_ALPHA = 0.10
SEED = 42


def horizon_steps(hours: int, spm: int) -> int:
    """Convert an hours-ahead horizon into number of dataset steps."""
    return hours * spm


def step_delta(name: str, steps: int) -> pd.Timedelta:
    """Duration of `steps` rows of dataset `name`."""
    freq = DATASETS[name]["freq"]
    return pd.to_timedelta(steps * (15 if freq == "15min" else 60), unit="min")
