"""yfinance 資料來源（Yahoo Finance）。

優點：免費、簡單、可拿到還原權值股價（auto_adjust）與長期歷史資料。
缺點：非官方 API，偶爾會被限流；台股部分冷門個股資料品質較差。
"""

from __future__ import annotations

import pandas as pd

from stock_data.symbols import to_yahoo_symbol

COLUMNS = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}


def download(
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    market: str = "twse",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """下載單一個股日線資料。

    回傳以日期為索引的 DataFrame，欄位：open, high, low, close, volume。
    若上市（.TW）查不到資料，會自動改試上櫃（.TWO）。
    """
    return download_resolved(symbol, start, end, market, auto_adjust)[0]


def download_resolved(
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    market: str = "twse",
    auto_adjust: bool = True,
) -> tuple[pd.DataFrame, str]:
    """同 download()，另外回傳實際抓到資料的 Yahoo 代號（供快取記住市場別）。"""
    import yfinance as yf

    yahoo_symbol = to_yahoo_symbol(symbol, market=market)
    df = _fetch(yf, yahoo_symbol, start, end, auto_adjust)

    # 沒帶後綴且 .TW 查無資料時，改試上櫃市場
    if df.empty and yahoo_symbol.endswith(".TW") and "." not in symbol:
        tpex_symbol = to_yahoo_symbol(symbol, market="tpex")
        tpex_df = _fetch(yf, tpex_symbol, start, end, auto_adjust)
        if not tpex_df.empty:
            return tpex_df, tpex_symbol
    return df, yahoo_symbol


def _fetch(yf, yahoo_symbol: str, start, end, auto_adjust) -> pd.DataFrame:
    df = yf.download(
        yahoo_symbol,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        multi_level_index=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=COLUMNS)[list(COLUMNS.values())]
    df.index.name = "date"
    return df
