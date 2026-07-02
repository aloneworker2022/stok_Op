"""技術指標計算（全部因果、只用過去資料，避免前視偏誤）。

所有函式都以「當日與過去 N 日」計算，pandas 的 rolling/ewm 預設就是往回看，
不會用到未來資料。輸出的欄位之後在 dataset.py 會再轉成適合 RL 的特徵
（多半改成報酬率、比值、0~1 區間），而不是直接餵原始股價。
"""

from __future__ import annotations

import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """簡單移動平均。"""
    return series.rolling(window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """指數移動平均。"""
    return series.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """相對強弱指標 RSI（0~100），用 Wilder 平滑。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Wilder 平滑等同 alpha = 1/window 的 EMA
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    """MACD：回傳 macd（快慢線差）、signal（訊號線）、hist（柱狀）。"""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "macd_signal": signal_line, "macd_hist": hist})


def stochastic_kd(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 9,
    smooth_k: int = 3,
    smooth_d: int = 3,
) -> pd.DataFrame:
    """KD 隨機指標（0~100）：回傳 k、d。"""
    lowest = low.rolling(window).min()
    highest = high.rolling(window).max()
    rng = (highest - lowest).replace(0.0, pd.NA)
    raw_k = 100 * (close - lowest) / rng
    k = raw_k.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()
    return pd.DataFrame({"kd_k": k, "kd_d": d})


def bollinger(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """布林通道：回傳 upper、mid、lower，以及 pctb（收盤在通道中的相對位置）
    與 bandwidth（通道寬度 / 中線，越大代表波動越劇烈）。"""
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    width = (upper - lower).replace(0.0, pd.NA)
    pctb = (close - lower) / width
    bandwidth = (upper - lower) / mid
    return pd.DataFrame(
        {
            "bb_upper": upper,
            "bb_mid": mid,
            "bb_lower": lower,
            "bb_pctb": pctb,
            "bb_bandwidth": bandwidth,
        }
    )


def add_all(df: pd.DataFrame) -> pd.DataFrame:
    """在原始 OHLCV DataFrame 上補齊所有指標欄位，回傳新的 DataFrame。

    輸入需含 open/high/low/close/volume（欄位名小寫），索引為日期。
    """
    required = {"high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要欄位：{sorted(missing)}")

    out = df.copy()
    close, high, low = out["close"], out["high"], out["low"]

    out["sma_5"] = sma(close, 5)
    out["sma_20"] = sma(close, 20)
    out["sma_60"] = sma(close, 60)
    out["ema_12"] = ema(close, 12)
    out["ema_26"] = ema(close, 26)
    out["rsi_14"] = rsi(close, 14)
    out = out.join(macd(close))
    out = out.join(stochastic_kd(high, low, close))
    out = out.join(bollinger(close))
    return out
