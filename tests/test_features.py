"""特徵工程測試：指標正確性、因果性（無前視偏誤）、正規化防洩漏。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from features import dataset, indicators
from features.dataset import FEATURE_COLUMNS
from tests.conftest import make_ohlcv


def test_rsi_bounded(ohlcv):
    r = indicators.rsi(ohlcv["close"], 14).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_add_all_adds_columns(ohlcv):
    out = indicators.add_all(ohlcv)
    for col in ("rsi_14", "macd_hist", "kd_k", "bb_pctb", "sma_20"):
        assert col in out.columns


def test_indicators_are_causal(ohlcv):
    """在資料前綴上計算的指標，應等於整段計算後取同一前綴——代表沒用到未來。"""
    cut = 300
    full = indicators.add_all(ohlcv)
    prefix = indicators.add_all(ohlcv.iloc[:cut])
    common = full.iloc[:cut][["rsi_14", "macd_hist", "kd_k", "bb_pctb"]]
    pd.testing.assert_frame_equal(
        common, prefix[["rsi_14", "macd_hist", "kd_k", "bb_pctb"]], check_exact=False
    )


def test_build_features_no_nan(ohlcv):
    feat = dataset.build_features(ohlcv)
    assert not feat.isna().any().any()
    assert set(FEATURE_COLUMNS + ["close", "ret_fwd"]) == set(feat.columns)


def test_ret_fwd_is_next_day_return(ohlcv):
    feat = dataset.build_features(ohlcv)
    close = feat["close"]
    expected = close.shift(-1) / close - 1
    # 最後一列已被 dropna 去掉，其餘應相符
    np.testing.assert_allclose(
        feat["ret_fwd"].iloc[:-1], expected.iloc[:-1], rtol=1e-9, atol=1e-9
    )


def test_split_is_chronological(ohlcv):
    feat = dataset.build_features(ohlcv)
    split = dataset.split_by_date(feat, train_end="2020-12-31", val_end="2021-03-31")
    assert split.train.index.max() <= pd.Timestamp("2020-12-31")
    assert split.val.index.min() > pd.Timestamp("2020-12-31")
    assert split.test.index.min() > pd.Timestamp("2021-03-31")
    assert len(split.train) + len(split.val) + len(split.test) == len(feat)


def test_standardizer_uses_train_stats_only(ohlcv):
    feat = dataset.build_features(ohlcv)
    split = dataset.split_by_date(feat, train_end="2020-12-31", val_end="2021-03-31")
    scaler = dataset.Standardizer().fit(split.train)
    train_scaled = scaler.transform(split.train)
    # 訓練段標準化後平均≈0、標準差≈1
    np.testing.assert_allclose(train_scaled[FEATURE_COLUMNS].mean(), 0, atol=1e-9)
    np.testing.assert_allclose(train_scaled[FEATURE_COLUMNS].std(), 1, atol=1e-6)
    # 測試段用的是訓練統計量，平均通常不會剛好 0（沒有洩漏）
    test_scaled = scaler.transform(split.test)
    assert abs(test_scaled[FEATURE_COLUMNS].mean().mean()) > 1e-6
    # close 欄位不被縮放
    pd.testing.assert_series_equal(train_scaled["close"], split.train["close"])
