#!/usr/bin/env python3
"""台股資料下載 CLI。

範例：
    # 用 yfinance 下載台積電、鴻海近五年日線，存到 data/
    python download.py 2330 2317 --start 2021-01-01

    # 改用證交所官方 API（速度較慢，逐月抓）
    python download.py 2330 --source twse --start 2026-01-01

    # 改用 FinMind
    python download.py 2330 --source finmind --start 2021-01-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from stock_data import normalize_symbol
from stock_data import finmind_source, twse_source, yfinance_source


def main() -> int:
    parser = argparse.ArgumentParser(description="台股日線資料下載工具")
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
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for symbol in args.symbols:
        print(f"下載 {symbol}（來源：{args.source}）...", flush=True)
        try:
            df = _download(symbol, args)
        except Exception as exc:  # noqa: BLE001 - 單檔失敗不影響其他檔
            print(f"  失敗：{exc}", file=sys.stderr)
            failed.append(symbol)
            continue

        if df.empty:
            print(f"  查無資料：{symbol}", file=sys.stderr)
            failed.append(symbol)
            continue

        out_path = out_dir / f"{normalize_symbol(symbol)}_{args.source}.csv"
        df.to_csv(out_path, encoding="utf-8-sig")
        print(f"  共 {len(df)} 筆 → {out_path}")

    if failed:
        print(f"\n以下代號下載失敗：{', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _download(symbol: str, args):
    if args.source == "twse":
        return twse_source.download(normalize_symbol(symbol), start=args.start, end=args.end)
    if args.source == "finmind":
        return finmind_source.download(normalize_symbol(symbol), start=args.start, end=args.end)
    return yfinance_source.download(symbol, start=args.start, end=args.end)


if __name__ == "__main__":
    sys.exit(main())
