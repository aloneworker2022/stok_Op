"""技術指標與 K 線型態（TA-Lib）——參數可設定、型態可挑選。

把 storage 讀進來的日線資料（欄位 open/high/low/close/volume）依設定算出技術
指標與選定的 K 線型態，產生給 AI 特徵工程用的資料集（*_features.csv）。

用 FeatureConfig 控制所有參數（MA/EMA/RSI/KD/MACD/布林/ATR/量能均線週期，
以及要納入哪些 K 線型態）。K 線型態每欄輸出 -100 / 0 / +100（看跌 / 無 / 看漲）。

    from stock_data import indicators
    cfg = indicators.FeatureConfig(ma_periods=(5, 20, 50), kd=(9, 3, 3))
    feat = indicators.build_features(df, cfg)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# 61 種 TA-Lib K 線型態的中文名稱（TA-Lib 函式名 → 中文）。
PATTERN_ZH = {
    "CDL2CROWS": "兩隻烏鴉",
    "CDL3BLACKCROWS": "三隻烏鴉（黑三兵）",
    "CDL3INSIDE": "三內部上升/下降",
    "CDL3LINESTRIKE": "三線打擊",
    "CDL3OUTSIDE": "三外部上升/下降",
    "CDL3STARSINSOUTH": "南方三星",
    "CDL3WHITESOLDIERS": "紅三兵（三白兵）",
    "CDLABANDONEDBABY": "棄嬰",
    "CDLADVANCEBLOCK": "前進阻擋（大敵當前）",
    "CDLBELTHOLD": "捉腰帶線",
    "CDLBREAKAWAY": "脫離",
    "CDLCLOSINGMARUBOZU": "收盤光頭光腳",
    "CDLCONCEALBABYSWALL": "藏嬰吞沒",
    "CDLCOUNTERATTACK": "反擊線",
    "CDLDARKCLOUDCOVER": "烏雲罩頂",
    "CDLDOJI": "十字線",
    "CDLDOJISTAR": "星形十字",
    "CDLDRAGONFLYDOJI": "蜻蜓十字（T 字線）",
    "CDLENGULFING": "吞噬",
    "CDLEVENINGDOJISTAR": "夜星十字",
    "CDLEVENINGSTAR": "夜星",
    "CDLGAPSIDESIDEWHITE": "跳空並列陽線",
    "CDLGRAVESTONEDOJI": "墓碑十字",
    "CDLHAMMER": "槌子",
    "CDLHANGINGMAN": "吊人",
    "CDLHARAMI": "母子（孕育）",
    "CDLHARAMICROSS": "母子十字",
    "CDLHIGHWAVE": "高浪線（長腳）",
    "CDLHIKKAKE": "陷阱（Hikkake）",
    "CDLHIKKAKEMOD": "修正陷阱",
    "CDLHOMINGPIGEON": "家鴿",
    "CDLIDENTICAL3CROWS": "相同三烏鴉",
    "CDLINNECK": "頸內線",
    "CDLINVERTEDHAMMER": "倒槌子",
    "CDLKICKING": "反衝形態",
    "CDLKICKINGBYLENGTH": "反衝形態（依長判斷）",
    "CDLLADDERBOTTOM": "梯底",
    "CDLLONGLEGGEDDOJI": "長腳十字",
    "CDLLONGLINE": "長實體",
    "CDLMARUBOZU": "光頭光腳",
    "CDLMATCHINGLOW": "相同低價",
    "CDLMATHOLD": "鋪墊",
    "CDLMORNINGDOJISTAR": "晨星十字",
    "CDLMORNINGSTAR": "晨星",
    "CDLONNECK": "頸上線",
    "CDLPIERCING": "貫穿線",
    "CDLRICKSHAWMAN": "黃包車伕（長腳十字）",
    "CDLRISEFALL3METHODS": "上升/下降三法",
    "CDLSEPARATINGLINES": "分離線",
    "CDLSHOOTINGSTAR": "流星",
    "CDLSHORTLINE": "短實體",
    "CDLSPINNINGTOP": "紡錘線",
    "CDLSTALLEDPATTERN": "停滯形態",
    "CDLSTICKSANDWICH": "條形三明治",
    "CDLTAKURI": "探水竿（長下影十字）",
    "CDLTASUKIGAP": "跳空並列",
    "CDLTHRUSTING": "插入線",
    "CDLTRISTAR": "三星",
    "CDLUNIQUE3RIVER": "奇特三川床",
    "CDLUPSIDEGAP2CROWS": "向上跳空兩烏鴉",
    "CDLXSIDEGAP3METHODS": "跳空三法",
}

# UI 預設勾選的常見型態（func 名）。
DEFAULT_PATTERNS = (
    "CDL3WHITESOLDIERS", "CDL3BLACKCROWS", "CDLMORNINGSTAR", "CDLEVENINGSTAR",
    "CDLENGULFING", "CDLHARAMI", "CDLHAMMER", "CDLINVERTEDHAMMER",
    "CDLHANGINGMAN", "CDLSHOOTINGSTAR", "CDLDOJI", "CDLPIERCING",
    "CDLDARKCLOUDCOVER", "CDLTRISTAR",
)


@dataclass
class FeatureConfig:
    """特徵計算設定。週期用 tuple；patterns=None 代表全部 61 種、()代表不算型態。"""

    ma_periods: tuple[int, ...] = (5, 10, 20, 60)
    ema_periods: tuple[int, ...] = ()
    rsi_periods: tuple[int, ...] = (6, 12, 24)
    kd: tuple[int, int, int] = (9, 3, 3)        # fastk_period, slowk_period, slowd_period
    macd: tuple[int, int, int] = (12, 26, 9)    # fast, slow, signal
    bb: tuple[int, float] = (20, 2.0)           # period, 標準差倍數
    atr_period: int = 14                        # 0 表示不算
    vol_ma_periods: tuple[int, ...] = (5, 20)
    patterns: tuple[str, ...] | None = None     # None=全部；()=不算；否則指定 func 名
    pattern_prefix: str = "cdl_"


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


def add_indicators(df: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """依 config 在 df 上新增技術指標欄位，回傳新的 DataFrame（不改動原輸入）。"""
    config = config or FeatureConfig()
    talib = _talib()
    a = _ohlcv(df)
    close, high, low, volume = a["close"], a["high"], a["low"], a["volume"]

    out = df.copy()

    for p in config.ma_periods:
        out[f"ma{p}"] = talib.SMA(close, timeperiod=p)
    for p in config.ema_periods:
        out[f"ema{p}"] = talib.EMA(close, timeperiod=p)
    for p in config.rsi_periods:
        out[f"rsi{p}"] = talib.RSI(close, timeperiod=p)

    if config.kd:
        fastk, slowk, slowd = config.kd
        k, d = talib.STOCH(
            high, low, close,
            fastk_period=fastk, slowk_period=slowk, slowk_matype=0,
            slowd_period=slowd, slowd_matype=0,
        )
        out["kd_k"], out["kd_d"] = k, d

    if config.macd:
        fast, slow, signal = config.macd
        macd, macd_signal, macd_hist = talib.MACD(
            close, fastperiod=fast, slowperiod=slow, signalperiod=signal
        )
        out["macd"], out["macd_signal"], out["macd_hist"] = macd, macd_signal, macd_hist

    if config.bb:
        period, ndev = config.bb
        upper, mid, lower = talib.BBANDS(close, timeperiod=period, nbdevup=ndev, nbdevdn=ndev, matype=0)
        out["bb_upper"], out["bb_mid"], out["bb_lower"] = upper, mid, lower

    if config.atr_period:
        out[f"atr{config.atr_period}"] = talib.ATR(high, low, close, timeperiod=config.atr_period)

    for p in config.vol_ma_periods:
        out[f"vol_ma{p}"] = talib.SMA(volume, timeperiod=p)

    return out


def all_patterns() -> list[str]:
    """回傳 TA-Lib 全部 K 線型態的函式名（CDL 開頭）。"""
    return _talib().get_function_groups()["Pattern Recognition"]


def pattern_options() -> list[tuple[str, str]]:
    """回傳 (func 名, 中文標籤) 清單，供 UI 挑選（未知中文者用函式名）。"""
    return [(name, PATTERN_ZH.get(name, name)) for name in all_patterns()]


def add_patterns(
    df: pd.DataFrame, patterns: tuple[str, ...] | list[str] | None = None, prefix: str = "cdl_"
) -> pd.DataFrame:
    """新增選定的 K 線型態欄位（patterns=None 代表全部 61 種）。

    每欄值為 -100 / 0 / +100：+100 看漲型態、-100 看跌型態、0 未出現。
    欄位名為 prefix + 型態名（去掉 CDL、小寫），例如 cdl_engulfing。
    """
    talib = _talib()
    a = _ohlcv(df)
    op, high, low, close = a["open"], a["high"], a["low"], a["close"]

    names = list(patterns) if patterns is not None else all_patterns()
    out = df.copy()
    for name in names:
        col = prefix + name[len("CDL"):].lower()
        out[col] = getattr(talib, name)(op, high, low, close)
    return out


def build_features(df: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """依 config 一次算好技術指標與選定的 K 線型態，回傳完整特徵 DataFrame。"""
    config = config or FeatureConfig()
    out = add_indicators(df, config)
    # patterns=() 表示不算；None 表示全部；否則為指定清單
    if config.patterns is None or len(config.patterns) > 0:
        out = add_patterns(out, config.patterns, prefix=config.pattern_prefix)
    return out


def describe_patterns(df: pd.DataFrame, prefix: str = "cdl_") -> pd.DataFrame:
    """把已算好型態的資料整理成「哪天出現哪些型態」的易讀表（只列有出現的日子）。

    回傳欄位：date（索引）、direction（看漲/看跌）、patterns（中文型態，頓號分隔）。
    需先經過 add_patterns / build_features。
    """
    zh_by_col = {
        prefix + name[len("CDL"):].lower(): PATTERN_ZH.get(name, name)
        for name in all_patterns()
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
