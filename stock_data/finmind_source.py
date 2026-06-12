"""FinMind 資料來源。

優點：台股資料最齊全的免費來源 —— 除了股價，還有三大法人買賣超、融資融券、
      除權息、財報、月營收等 50+ 種資料集，做 AI 特徵工程非常好用。
缺點：免費版有請求次數限制（未註冊每小時較低，註冊取得 token 後額度較高）。

官網：https://finmindtrade.com/
註冊後把 token 放到環境變數 FINMIND_TOKEN 即可。
"""

from __future__ import annotations

import os

import pandas as pd
import requests

API_URL = "https://api.finmindtrade.com/api/v4/data"

COLUMNS = {
    "open": "open",
    "max": "high",
    "min": "low",
    "close": "close",
    "Trading_Volume": "volume",
    "Trading_money": "turnover",
    "Trading_turnover": "transactions",
}


def download(
    symbol: str,
    start: str,
    end: str | None = None,
    dataset: str = "TaiwanStockPrice",
    token: str | None = None,
) -> pd.DataFrame:
    """下載個股資料（預設日線股價，可換其他 dataset，如 TaiwanStockInstitutionalInvestorsBuySell）。

    回傳以日期為索引的 DataFrame；股價資料欄位為
    open, high, low, close, volume, turnover, transactions。
    """
    params = {
        "dataset": dataset,
        "data_id": symbol,
        "start_date": start,
    }
    if end:
        params["end_date"] = end
    token = token or os.environ.get("FINMIND_TOKEN")
    if token:
        params["token"] = token

    resp = requests.get(API_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("status") != 200:
        raise RuntimeError(f"FinMind API 錯誤：{payload.get('msg')}")

    df = pd.DataFrame(payload.get("data", []))
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").drop(columns=["stock_id"], errors="ignore")
    if dataset == "TaiwanStockPrice":
        df = df.rename(columns=COLUMNS)[list(COLUMNS.values())]
    return df
