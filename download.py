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

import pandas as pd

from stock_data.updater import update_symbol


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

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.today().normalize()

    failed = []
    for symbol in args.symbols:
        try:
            update_symbol(symbol, args.source, start, end, args.out, args.full, log=print)
        except Exception as exc:  # noqa: BLE001 - 單檔失敗不影響其他檔
            print(f"  失敗：{exc}", file=sys.stderr)
            failed.append(symbol)

    if failed:
        print(f"\n以下代號下載失敗：{', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
