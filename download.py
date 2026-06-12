#!/usr/bin/env python3
"""台股資料下載 CLI（支援增量更新）。

已有 CSV 快取時只補缺少的日期區段；用 --full 可強制整段重新下載。

範例：
    # 用 yfinance 下載台積電、鴻海近五年日線，存到 data/
    python download.py 2330 2317 --start 2021-01-01

    # 之後每天重跑同樣指令即可增量補上新資料
    python download.py 2330 2317 --start 2021-01-01

    # 除權息後建議重抓（還原股價整段會變）
    python download.py 2330 --start 2021-01-01 --full

    # 改用證交所官方 API（速度較慢，逐月抓）
    python download.py 2330 --source twse --start 2026-01-01

    # 改用 FinMind
    python download.py 2330 --source finmind --start 2021-01-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from stock_data import normalize_symbol, storage
from stock_data import finmind_source, twse_source, yfinance_source


def main() -> int:
    parser = argparse.ArgumentParser(description="台股日線資料下載工具（增量更新）")
    parser.add_argument("symbols", nargs="+", help="股票代號，例如 2330 2317 或 5483.TWO")
    parser.add_argument(
        "--source",
        choices=["yfinance", "twse", "finmind"],
        default="yfinance",
        help="資料來源（預設 yfinance）",
    )
    parser.add_argument("--start", default="2021-01-01", help="起始日期 YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="結束日期 YYYY-MM-DD（預設到今天）")
    parser.add_argument("--out", default="data", help="輸出資料夾（預設 data/）")
    parser.add_argument("--full", action="store_true", help="忽略既有快取，整段重新下載")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.today().normalize()

    failed = []
    for symbol in args.symbols:
        out_path = out_dir / f"{normalize_symbol(symbol)}_{args.source}.csv"
        try:
            _update_one(symbol, out_path, start, end, args)
        except Exception as exc:  # noqa: BLE001 - 單檔失敗不影響其他檔
            print(f"  失敗：{exc}", file=sys.stderr)
            failed.append(symbol)

    if failed:
        print(f"\n以下代號下載失敗：{', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _update_one(
    symbol: str, out_path: Path, start: pd.Timestamp, end: pd.Timestamp, args
) -> None:
    if args.full:
        existing, meta = pd.DataFrame(), {}
    else:
        existing, meta = storage.load(out_path), storage.load_meta(out_path)

    covered = _covered_range(existing, meta)
    ranges = storage.missing_ranges(covered, start, end)
    if not ranges:
        print(f"{symbol}：已是最新（{len(existing)} 筆，無缺少日期）")
        return

    new_frames = []
    resolved_symbol = meta.get("yahoo_symbol")
    for range_start, range_end in ranges:
        print(
            f"{symbol}：下載 {range_start:%Y-%m-%d} ~ {range_end:%Y-%m-%d}"
            f"（來源：{args.source}）...",
            flush=True,
        )
        frame, resolved = _download(
            symbol, range_start, range_end, args.source, resolved_symbol
        )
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
    new_meta = {
        "start": f"{covered_start:%Y-%m-%d}",
        "end": f"{covered_end:%Y-%m-%d}",
    }
    if resolved_symbol:
        new_meta["yahoo_symbol"] = resolved_symbol
    storage.save_meta(out_path, new_meta)

    print(f"  新增 {added} 筆，共 {len(df)} 筆 → {out_path}")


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


if __name__ == "__main__":
    sys.exit(main())
