"""技術指標與 K 線型態（TA-Lib）。

把 storage 讀進來的日線資料（欄位 open/high/low/close/volume）加上常用技術
指標與 TA-Lib 的 61 種 K 線型態，產生給 AI 特徵工程用的資料集。

指標預設涵蓋 README 規劃的：MA、KD、RSI、MACD、布林通道，另補上
成交量均線與 ATR。K 線型態直接用 TA-Lib 的 Pattern Recognition（CDL 系列），
每個型態輸出 -100 / 0 / +100（看跌 / 無 / 看漲），欄位名為 cdl_ 開頭。

用法：
    from stock_data import indicators
    feat = indicators.build_features(df)          # 指標 + 型態
    feat = indicators.build_features(df, patterns=False)  # 只要指標
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 台股常用週期：5 週線、10 雙週、20 月線、60 季線
MA_PERIODS = (5, 10, 20, 60)
RSI_PERIODS = (6, 12, 24)
VOL_MA_PERIODS = (5, 20)

# 常見 K 線型態的中文名稱（TA-Lib 函式名 → 中文），供 describe_patterns 使用。
# 未列出的型態仍會照樣計算，只是沒有中文對照。
PATTERN_ZH = {
    "CDLDOJI": "十字線",
    "CDLDOJISTAR": "星形十字",
    "CDLDRAGONFLYDOJI": "蜻蜓十字（T 字線）",
    "CDLGRAVESTONEDOJI": "墓碑十字",
    "CDLHAMMER": "槌子",
    "CDLINVERTEDHAMMER": "倒槌子",
    "CDLHANGINGMAN": "吊人",
    "CDLSHOOTINGSTAR": "流星",
    "CDLENGULFING": "吞噬",
    "CDLHARAMI": "母子（孕育）",
    "CDLHARAMICROSS": "母子十字",
    "CDLMORNINGSTAR": "晨星",
    "CDLEVENINGSTAR": "夜星",
    "CDLMORNINGDOJISTAR": "晨星十字",
    "CDLEVENINGDOJISTAR": "夜星十字",
    "CDL3WHITESOLDIERS": "紅三兵",
    "CDL3BLACKCROWS": "黑三兵（三隻烏鴉）",
    "CDLPIERCING": "貫穿線",
    "CDLDARKCLOUDCOVER": "烏雲罩頂",
    "CDLMARUBOZU": "光頭光腳（實體 K）",
    "CDLSPINNINGTOP": "紡錘線",
    "CDL3INSIDE": "三內部上升/下降",
    "CDL3OUTSIDE": "三外部上升/下降",
    "CDLABANDONEDBABY": "棄嬰",
    "CDLTASUKIGAP": "跳空並排",
}


def _talib():
    """延遲載入 TA-Lib，未安裝時給出清楚的中文提示。"""
    try:
        import talib
    except ImportError as exc:  # pragma: no cover - 環境相依
        raise ImportError(
            "需要 TA-Lib 才能計算技術指標／K 線型態，請先安裝：\n"
            "  pip install TA-Lib\n"
            "（近期 PyPI 已提供內含 C 函式庫的預編譯 wheel；"
            "若失敗請參考 https://github.com/TA-Lib/ta-lib-python 安裝底層 C 函式庫）"
        ) from exc
    return talib


def _ohlcv(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """取出 TA-Lib 需要的 float64 陣列，並檢查欄位齊全。"""
    missing = [c for c in ("open", "high", "low", "close", "volume") if c not in df.columns]
    if missing:
        raise ValueError(f"資料缺少欄位：{', '.join(missing)}")
    return {c: df[c].astype("float64").to_numpy() for c in ("open", "high", "low", "close", "volume")}


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """在 df 上新增技術指標欄位，回傳新的 DataFrame（不改動原輸入）。"""
    talib = _talib()
    a = _ohlcv(df)
    close, high, low, volume = a["close"], a["high"], a["low"], a["volume"]

    out = df.copy()

    # 均線（收盤 SMA / EMA）
    for p in MA_PERIODS:
        out[f"ma{p}"] = talib.SMA(close, timeperiod=p)
        out[f"ema{p}"] = talib.EMA(close, timeperiod=p)

    # RSI
    for p in RSI_PERIODS:
        out[f"rsi{p}"] = talib.RSI(close, timeperiod=p)

    # KD（台股慣用 9,3,3；TA-Lib STOCH 回傳 slowk / slowd）
    k, d = talib.STOCH(
        high, low, close,
        fastk_period=9, slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0,
    )
    out["kd_k"] = k
    out["kd_d"] = d

    # MACD（12,26,9）
    macd, macd_signal, macd_hist = talib.MACD(
        close, fastperiod=12, slowperiod=26, signalperiod=9
    )
    out["macd"] = macd
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist

    # 布林通道（20,2）
    bb_upper, bb_mid, bb_lower = talib.BBANDS(
        close, timeperiod=20, nbdevup=2, nbdevdn=2, matype=0
    )
    out["bb_upper"] = bb_upper
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower

    # ATR（14）與成交量均線
    out["atr14"] = talib.ATR(high, low, close, timeperiod=14)
    for p in VOL_MA_PERIODS:
        out[f"vol_ma{p}"] = talib.SMA(volume, timeperiod=p)

    return out


def pattern_names() -> list[str]:
    """回傳 TA-Lib 全部 K 線型態的函式名（CDL 開頭）。"""
    return _talib().get_function_groups()["Pattern Recognition"]


def add_patterns(df: pd.DataFrame, prefix: str = "cdl_") -> pd.DataFrame:
    """新增 TA-Lib 全部 61 種 K 線型態欄位。

    每欄值為 -100 / 0 / +100：+100 看漲型態、-100 看跌型態、0 未出現。
    欄位名為 prefix + 型態名（去掉 CDL、小寫），例如 cdl_engulfing。
    """
    talib = _talib()
    a = _ohlcv(df)
    op, high, low, close = a["open"], a["high"], a["low"], a["close"]

    out = df.copy()
    for name in talib.get_function_groups()["Pattern Recognition"]:
        col = prefix + name[len("CDL"):].lower()
        out[col] = getattr(talib, name)(op, high, low, close)
    return out


def build_features(df: pd.DataFrame, patterns: bool = True) -> pd.DataFrame:
    """一次算好技術指標（+ 選配 K 線型態），回傳完整特徵 DataFrame。"""
    out = add_indicators(df)
    if patterns:
        out = add_patterns(out)
    return out


def describe_patterns(df: pd.DataFrame, prefix: str = "cdl_") -> pd.DataFrame:
    """把已算好型態的資料整理成「哪天出現哪些型態」的易讀表（只列有出現的日子）。

    回傳欄位：date（索引）、direction（看漲/看跌）、patterns（中文型態，逗號分隔）。
    需先經過 add_patterns / build_features。
    """
    zh_by_col = {
        prefix + name[len("CDL"):].lower(): PATTERN_ZH.get(name, name)
        for name in pattern_names()
    }
    cdl_cols = [c for c in df.columns if c in zh_by_col]
    if not cdl_cols:
        raise ValueError("找不到 K 線型態欄位，請先呼叫 add_patterns / build_features")

    rows = []
    for date, row in df[cdl_cols].iterrows():
        hits = row[row != 0]
        if hits.empty:
            continue
        bull = [zh_by_col[c] for c in hits.index if hits[c] > 0]
        bear = [zh_by_col[c] for c in hits.index if hits[c] < 0]
        if bull:
            rows.append({"date": date, "direction": "看漲", "patterns": "、".join(bull)})
        if bear:
            rows.append({"date": date, "direction": "看跌", "patterns": "、".join(bear)})

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.set_index("date")
    return result
