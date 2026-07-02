#!/usr/bin/env python3
"""技術指標／K 線型態資料集產生 CLI。

讀取 download.py 產生的日線 CSV，用 TA-Lib 算出技術指標（MA、KD、RSI、MACD、
布林通道、ATR、量能均線）與 61 種 K 線型態，輸出成 *_features.csv 供 AI 使用。

範例：
    # 先下載資料（見 download.py），再產生特徵
    python download.py 2330 --start 2021-01-01
    python features.py 2330 --start 2021-01-01

    # 只算指標、不含 K 線型態
    python features.py 2330 --no-patterns

    # 直接指定輸入 CSV
    python features.py --csv data/2330_yfinance.csv

    # 順便印出最近出現的 K 線型態
    python features.py 2330 --show-patterns
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from stock_data import indicators, normalize_symbol, storage


def main() -> int:
    parser = argparse.ArgumentParser(description="技術指標／K 線型態資料集產生工具")
    parser.add_argument("symbols", nargs="*", help="股票代號，例如 2330 2317；用 --csv 時可省略")
    parser.add_argument("--source", choices=["yfinance", "twse", "finmind"], default="yfinance",
                        help="對應 download.py 的來源，用來組出輸入檔名（預設 yfinance）")
    parser.add_argument("--csv", default=None, help="直接指定輸入 CSV（指定後忽略 symbols/source）")
    parser.add_argument("--data", default="data", help="資料夾（預設 data/）")
    parser.add_argument("--no-patterns", action="store_true", help="不計算 K 線型態，只算技術指標")
    parser.add_argument("--show-patterns", action="store_true", help="額外印出最近出現的 K 線型態")
    args = parser.parse_args()

    inputs: list[Path] = []
    if args.csv:
        inputs.append(Path(args.csv))
    else:
        if not args.symbols:
            parser.error("請提供股票代號，或用 --csv 指定輸入檔")
        data_dir = Path(args.data)
        inputs = [data_dir / f"{normalize_symbol(s)}_{args.source}.csv" for s in args.symbols]

    failed = []
    for in_path in inputs:
        try:
            _build_one(in_path, patterns=not args.no_patterns, show=args.show_patterns)
        except Exception as exc:  # noqa: BLE001 - 單檔失敗不影響其他檔
            print(f"  失敗（{in_path.name}）：{exc}", file=sys.stderr)
            failed.append(in_path.name)

    if failed:
        print(f"\n以下檔案處理失敗：{', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


def _build_one(in_path: Path, patterns: bool, show: bool) -> None:
    df = storage.load(in_path)
    if df.empty:
        raise FileNotFoundError(f"找不到或空的輸入檔，請先用 download.py 下載：{in_path}")

    config = indicators.FeatureConfig(patterns=None if patterns else ())
    feat = indicators.build_features(df, config)
    out_path = in_path.with_name(in_path.stem + "_features.csv")
    feat.to_csv(out_path, encoding="utf-8-sig")
    print(f"{in_path.name}：{len(feat)} 筆 × {feat.shape[1]} 欄 → {out_path}")

    if show and patterns:
        recent = indicators.describe_patterns(feat).tail(10)
        if recent.empty:
            print("  近期無明顯 K 線型態")
        else:
            print("  最近的 K 線型態：")
            for date, row in recent.iterrows():
                print(f"    {date:%Y-%m-%d} [{row['direction']}] {row['patterns']}")


if __name__ == "__main__":
    sys.exit(main())
