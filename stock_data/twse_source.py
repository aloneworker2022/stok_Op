"""證交所（TWSE）官方 API 資料來源。

優點：官方資料、最準確、不需 API key。
缺點：一次只能抓一個月、只有上市股票、有 IP 限流（抓多檔要放慢速度）。

API 文件：https://www.twse.com.tw/zh/page/trading/exchange/STOCK_DAY.html
"""

from __future__ import annotations

import time
from datetime import date

import pandas as pd
import requests

API_URL = "https://www.twse.com.tw/exchangeReport/STOCK_DAY"

# 證交所對同一 IP 有限流，連續請求之間的間隔秒數
REQUEST_INTERVAL = 3.0


def download(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    """下載上市個股日線資料（逐月抓取後合併）。

    start / end 格式為 YYYY-MM-DD；end 省略時抓到今天。
    回傳以日期為索引的 DataFrame，欄位：open, high, low, close, volume, turnover, transactions。
    """
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end) if end else date.today()

    frames = []
    for year, month in _iter_months(start_date, end_date):
        frame = _fetch_month(symbol, year, month)
        if not frame.empty:
            frames.append(frame)
        time.sleep(REQUEST_INTERVAL)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames)
    return df.loc[(df.index >= pd.Timestamp(start_date)) & (df.index <= pd.Timestamp(end_date))]


def _iter_months(start_date: date, end_date: date):
    year, month = start_date.year, start_date.month
    while (year, month) <= (end_date.year, end_date.month):
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def _fetch_month(symbol: str, year: int, month: int) -> pd.DataFrame:
    params = {"response": "json", "date": f"{year}{month:02d}01", "stockNo": symbol}
    resp = requests.get(API_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("stat") != "OK" or not payload.get("data"):
        return pd.DataFrame()

    rows = []
    for row in payload["data"]:
        # 欄位順序：日期, 成交股數, 成交金額, 開盤, 最高, 最低, 收盤, 漲跌價差, 成交筆數
        rows.append(
            {
                "date": _roc_to_timestamp(row[0]),
                "open": _to_float(row[3]),
                "high": _to_float(row[4]),
                "low": _to_float(row[5]),
                "close": _to_float(row[6]),
                "volume": _to_int(row[1]),
                "turnover": _to_int(row[2]),
                "transactions": _to_int(row[8]),
            }
        )
    return pd.DataFrame(rows).set_index("date")


def _roc_to_timestamp(roc_date: str) -> pd.Timestamp:
    """民國日期（113/01/02）轉西元 Timestamp。"""
    y, m, d = roc_date.split("/")
    return pd.Timestamp(int(y) + 1911, int(m), int(d))


def _to_float(value: str) -> float | None:
    value = value.replace(",", "").strip()
    # 全額交割或無成交時會出現 "--"
    return None if value in ("--", "") else float(value)


def _to_int(value: str) -> int:
    return int(value.replace(",", "").strip() or 0)
