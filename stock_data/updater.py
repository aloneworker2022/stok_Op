"""下載／增量更新的共用邏輯（CLI 與網頁版共用）。

把原本寫在 download.py 裡的更新流程抽出來，讓 download.py（命令列）與
webapp（網頁）都能呼叫同一份 update_symbol()，避免重複維護。
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

from stock_data import normalize_symbol, storage
from stock_data import finmind_source, twse_source, yfinance_source


def update_symbol(
    symbol: str,
    source: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    out_dir: Path | str = "data",
    full: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict:
    """下載或增量更新單一個股，回傳結果摘要 dict。

    dict 欄位：symbol, source, status（updated / up_to_date）、added（新增筆數）、
    total（總筆數）、path（輸出 CSV 路徑）。
    log：可選的訊息回呼（CLI 傳 print，網頁可收集訊息）；預設不輸出。
    """
    emit = log or (lambda _msg: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{normalize_symbol(symbol)}_{source}.csv"

    if full:
        existing, meta = pd.DataFrame(), {}
    else:
        existing, meta = storage.load(out_path), storage.load_meta(out_path)

    covered = _covered_range(existing, meta)
    ranges = storage.missing_ranges(covered, start, end)
    if not ranges:
        emit(f"{symbol}：已是最新（{len(existing)} 筆，無缺少日期）")
        return {
            "symbol": symbol, "source": source, "status": "up_to_date",
            "added": 0, "total": len(existing), "path": out_path,
        }

    new_frames = []
    resolved_symbol = meta.get("yahoo_symbol")
    for range_start, range_end in ranges:
        emit(f"{symbol}：下載 {range_start:%Y-%m-%d} ~ {range_end:%Y-%m-%d}（來源：{source}）...")
        frame, resolved = _download(symbol, range_start, range_end, source, resolved_symbol)
        new_frames.append(frame)
        # 只在真的抓到資料時記住 Yahoo 代號，避免把空範圍誤判成上市股
        if resolved and not frame.empty:
            resolved_symbol = resolved

    df = storage.merge(existing, new_frames)
    if df.empty:
        raise RuntimeError("查無資料")

    added = len(df) - len(existing)
    df.to_csv(out_path, encoding="utf-8-sig")

    # 涵蓋範圍的結尾最多記到昨天（今天盤中先跑過的話，明天還會再補今天的資料）
    yesterday = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    covered_start = min(start, covered[0]) if covered else start
    covered_end = max(df.index.max(), min(max(end, covered[1]) if covered else end, yesterday))
    new_meta = {"start": f"{covered_start:%Y-%m-%d}", "end": f"{covered_end:%Y-%m-%d}"}
    if resolved_symbol:
        new_meta["yahoo_symbol"] = resolved_symbol
    storage.save_meta(out_path, new_meta)

    emit(f"  新增 {added} 筆，共 {len(df)} 筆 → {out_path}")
    return {
        "symbol": symbol, "source": source, "status": "updated",
        "added": added, "total": len(df), "path": out_path,
    }


def _covered_range(
    existing: pd.DataFrame, meta: dict
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if meta.get("start") and meta.get("end"):
        return pd.Timestamp(meta["start"]), pd.Timestamp(meta["end"])
    # 舊版沒有 meta 檔的快取，退而用資料本身的日期範圍
    if not existing.empty:
        return existing.index.min(), existing.index.max()
    return None


def _download(
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    source: str,
    yahoo_symbol: str | None = None,
) -> tuple[pd.DataFrame, str | None]:
    """回傳 (資料, 實際使用的 Yahoo 代號)；非 yfinance 來源的代號為 None。"""
    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")
    if source == "twse":
        return twse_source.download(normalize_symbol(symbol), start_str, end_str), None
    if source == "finmind":
        return finmind_source.download(normalize_symbol(symbol), start_str, end_str), None
    # yfinance 的 end 參數不含當天，往後推一天才會包含 end 當日；
    # 已確認過的 Yahoo 代號直接沿用，避免重複嘗試 .TW/.TWO
    yf_end = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return yfinance_source.download_resolved(yahoo_symbol or symbol, start_str, yf_end)
