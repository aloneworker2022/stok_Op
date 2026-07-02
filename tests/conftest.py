"""測試共用：產生合成 OHLCV 資料（幾何隨機漫步），不需連網。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.02, size=n)
    close = 100 * np.cumprod(1 + rets)
    # 由收盤合成合理的開高低與成交量
    high = close * (1 + np.abs(rng.normal(0, 0.01, size=n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, size=n)))
    open_ = close * (1 + rng.normal(0, 0.005, size=n))
    volume = rng.integers(1_000, 50_000, size=n).astype(float)
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(dates, name="date"),
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()
