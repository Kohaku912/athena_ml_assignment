import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def hourly_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2017-01-01", periods=24 * 25, freq="h")
    n = len(idx)
    data = {
        "HUFL": 10 + 3 * np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, 0.1, n),
        "HULL": 2 + rng.normal(0, 0.1, n),
        "MUFL": 5 + rng.normal(0, 0.1, n),
        "MULL": 1 + rng.normal(0, 0.1, n),
        "LUFL": 3 + rng.normal(0, 0.1, n),
        "LULL": 1 + rng.normal(0, 0.1, n),
        "OT": 20 + 5 * np.sin(np.arange(n) / 24 * 2 * np.pi) + rng.normal(0, 0.2, n),
    }
    return pd.DataFrame(data, index=idx)
