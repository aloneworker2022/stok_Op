"""本地 CSV 快取與增量更新工具。

增量邏輯：每個 CSV 旁有一個 .meta.json 記錄「已涵蓋的日期範圍」
（涵蓋 ≠ 有資料，連假、週末抓過一次確認沒資料後就不再重抓），
更新時只下載涵蓋範圍之外的區段，合併去重後存回。
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load(path: Path | str) -> pd.DataFrame:
    """讀取既有 CSV 快取；檔案不存在時回傳空 DataFrame。"""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"], index_col="date")
    return df.sort_index()


def meta_path(csv_path: Path | str) -> Path:
    csv_path = Path(csv_path)
    return csv_path.with_name(csv_path.stem + ".meta.json")


def load_meta(csv_path: Path | str) -> dict:
    """讀取 CSV 對應的 meta 檔（已涵蓋範圍等）；不存在時回傳空 dict。"""
    path = meta_path(csv_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_meta(csv_path: Path | str, meta: dict) -> None:
    meta_path(csv_path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def missing_ranges(
    covered: tuple[pd.Timestamp, pd.Timestamp] | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """回傳已涵蓋範圍之外、需要下載的日期區段（最多兩段：之前、之後）。"""
    if covered is None:
        return [(start, end)]

    covered_start, covered_end = covered
    ranges = []
    if start < covered_start:
        ranges.append((start, covered_start - pd.Timedelta(days=1)))
    if end > covered_end:
        ranges.append((covered_end + pd.Timedelta(days=1), end))
    return ranges


def merge(existing: pd.DataFrame, new_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """合併既有與新下載的資料，同日期以新資料為準，依日期排序。"""
    frames = [f for f in [existing, *new_frames] if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    return df[~df.index.duplicated(keep="last")].sort_index()
