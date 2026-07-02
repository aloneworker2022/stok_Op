"""把原始 OHLCV 轉成適合強化學習的特徵矩陣。

三個重點，都是為了避免「回測很漂亮、實盤就崩」的常見陷阱：

1. **定態特徵**：不直接餵原始股價（非定態），而是用報酬率、比值、0~1 區間的
   指標。模型才學得動，也比較不會過擬合到某段價位。
2. **因果計算**：所有特徵只用當日與過去資料（見 indicators.py）。
3. **防資料洩漏的正規化**：標準化的平均數／標準差只用「訓練段」統計，
   再套用到驗證段與測試段——測試期完全看不到未來資訊。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from features import indicators

# 送進模型的特徵欄位（都是定態或有界的量）
FEATURE_COLUMNS = [
    "ret_1",        # 當日報酬率
    "ret_5",        # 近 5 日報酬率
    "ret_20",       # 近 20 日報酬率
    "close_sma5",   # 收盤 / 5 日均線 - 1
    "close_sma20",  # 收盤 / 20 日均線 - 1
    "close_sma60",  # 收盤 / 60 日均線 - 1
    "rsi_14",       # RSI / 100（0~1）
    "macd_hist_n",  # MACD 柱 / 收盤（正規化尺度）
    "kd_k",         # K / 100
    "kd_d",         # D / 100
    "bb_pctb",      # 布林 %b（收盤在通道中的位置）
    "bb_bandwidth", # 布林帶寬（波動度）
    "vol_ratio",    # 成交量 / 20 日均量 - 1
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """從 OHLCV 產生特徵矩陣，額外保留 close 與 ret_fwd 供環境計算報酬與獎勵。

    回傳欄位 = FEATURE_COLUMNS + ["close", "ret_fwd"]，並已去掉暖身期的 NaN 列。
    ret_fwd 是「明日報酬率」，只給環境算 reward 用，不可放進 observation。
    """
    ind = indicators.add_all(df)
    close = ind["close"]

    feat = pd.DataFrame(index=ind.index)
    feat["ret_1"] = close.pct_change(1)
    feat["ret_5"] = close.pct_change(5)
    feat["ret_20"] = close.pct_change(20)
    feat["close_sma5"] = close / ind["sma_5"] - 1
    feat["close_sma20"] = close / ind["sma_20"] - 1
    feat["close_sma60"] = close / ind["sma_60"] - 1
    feat["rsi_14"] = ind["rsi_14"] / 100
    feat["macd_hist_n"] = ind["macd_hist"] / close
    feat["kd_k"] = ind["kd_k"] / 100
    feat["kd_d"] = ind["kd_d"] / 100
    feat["bb_pctb"] = ind["bb_pctb"]
    feat["bb_bandwidth"] = ind["bb_bandwidth"]

    if "volume" in ind.columns:
        vol_ma = ind["volume"].rolling(20).mean()
        feat["vol_ratio"] = ind["volume"] / vol_ma.replace(0.0, np.nan) - 1
    else:
        feat["vol_ratio"] = 0.0

    feat["close"] = close
    # 明日報酬率：reward 用「今天決定的部位、賺明天的漲跌」，最後一列沒有明天故為 NaN
    feat["ret_fwd"] = close.pct_change().shift(-1)

    feat = feat[FEATURE_COLUMNS + ["close", "ret_fwd"]]
    # 丟掉暖身期（指標 NaN）；最後一列 ret_fwd 為 NaN 也一併丟掉
    return feat.dropna()


@dataclass
class Split:
    """一次 walk-forward 切分的結果（皆為 build_features 的輸出格式）。"""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split_by_date(
    feat: pd.DataFrame, train_end: str, val_end: str
) -> Split:
    """依日期切成 訓練 / 驗證 / 測試 三段（時間順序，絕不隨機切）。

    train_end、val_end 皆為含當日的界線（YYYY-MM-DD）：
      train = (..., train_end]、val = (train_end, val_end]、test = (val_end, ...)
    """
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)
    if not train_end_ts < val_end_ts:
        raise ValueError("train_end 必須早於 val_end")

    idx = feat.index
    train = feat[idx <= train_end_ts]
    val = feat[(idx > train_end_ts) & (idx <= val_end_ts)]
    test = feat[idx > val_end_ts]
    return Split(train=train, val=val, test=test)


class Standardizer:
    """標準化器：只用訓練段的平均數／標準差，套用到所有段（防止資料洩漏）。

    只轉換 FEATURE_COLUMNS，close 與 ret_fwd 保持原值（環境要用真實報酬）。
    """

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns or FEATURE_COLUMNS
        self.mean_: pd.Series | None = None
        self.std_: pd.Series | None = None

    def fit(self, train: pd.DataFrame) -> "Standardizer":
        self.mean_ = train[self.columns].mean()
        # std 為 0 的欄位（常數）用 1 代替，避免除以 0
        self.std_ = train[self.columns].std().replace(0.0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("尚未 fit()")
        out = df.copy()
        out[self.columns] = (df[self.columns] - self.mean_) / self.std_
        return out

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train).transform(train)
