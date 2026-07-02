#!/usr/bin/env python3
"""端到端示範：資料 → 特徵 → 切分 → 環境，並和 buy&hold 基準比較。

此階段還沒接 RL 演算法（下一步才做），這裡用幾個「傻策略」驗證整條管線通順：
  - all_cash：一直空手（淨值恆為 1）
  - all_long：一直滿倉（等於 buy & hold）
  - random  ：隨機進出（會被交易成本磨損）

用法：
    python examples/rl_demo.py                # 用合成資料，免連網
    python examples/rl_demo.py 2330           # 用真實台股（需先能連 yfinance）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 讓 examples/ 底下直接執行時也能找到專案套件
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.trading_env import SingleStockTradingEnv, buy_and_hold_net_worth
from features import dataset
from features.dataset import FEATURE_COLUMNS


def _synthetic(n: int = 800, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.018, size=n)
    close = 100 * np.cumprod(1 + rets)
    high = close * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    volume = rng.integers(1_000, 50_000, n).astype(float)
    idx = pd.bdate_range("2019-01-01", periods=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(idx, name="date"),
    )


def _run(env, policy, rng=None) -> float:
    obs, _ = env.reset()
    done = False
    info = {}
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs, rng))
        done = term or trunc
    return info["net_worth"]


def main() -> int:
    if len(sys.argv) > 1:
        from stock_data import yfinance_source

        symbol = sys.argv[1]
        print(f"下載 {symbol} ...")
        df = yfinance_source.download(symbol, start="2018-01-01")
        if df.empty:
            print("查無資料，改用合成資料")
            df = _synthetic()
    else:
        print("使用合成資料（免連網）")
        df = _synthetic()

    feat = dataset.build_features(df)
    split = dataset.split_by_date(
        feat,
        train_end=str(feat.index[int(len(feat) * 0.6)].date()),
        val_end=str(feat.index[int(len(feat) * 0.8)].date()),
    )
    scaler = dataset.Standardizer().fit(split.train)
    test = scaler.transform(split.test)
    print(
        f"特徵 {len(feat)} 筆　訓練 {len(split.train)} / 驗證 {len(split.val)} / 測試 {len(split.test)}"
    )

    env = SingleStockTradingEnv(test, FEATURE_COLUMNS)
    rng = np.random.default_rng(0)

    results = {
        "all_cash": _run(env, lambda o, r: 0),
        "all_long": _run(env, lambda o, r: 1),
        "random": _run(env, lambda o, r: int(r.integers(0, 2)), rng),
    }
    baseline = buy_and_hold_net_worth(test)

    print("\n=== 測試段最終淨值（起始 = 1.0）===")
    for name, nw in results.items():
        print(f"  {name:9s}: {nw:.4f}  （報酬 {(nw - 1) * 100:+.2f}%）")
    print(f"  buy&hold : {baseline:.4f}  （報酬 {(baseline - 1) * 100:+.2f}%）")
    print("\n下一步：把 all_long / random 換成 PPO agent，看能不能穩定打贏 buy&hold。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
