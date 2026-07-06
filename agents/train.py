#!/usr/bin/env python3
"""用 PPO（stable-baselines3）訓練單股・只做多的交易 agent，並做 walk-forward 評估。

流程：資料 → 特徵 → 依日期切分（訓練/驗證/測試）→ 只用訓練段統計量標準化 →
在訓練段以隨機起點訓練 PPO → 在三段各自完整回測、與 buy&hold 對照。

用法：
    python -m agents.train                     # 合成資料，快速煙霧測試
    python -m agents.train 2330 --timesteps 200000
    python -m agents.train 2330 --train-end 2022-12-31 --val-end 2023-12-31
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from agents import backtest
from envs.trading_env import SingleStockTradingEnv
from features import dataset
from features.dataset import FEATURE_COLUMNS


def train_ppo(
    train_features: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
    timesteps: int = 100_000,
    seed: int = 0,
    window: int = 1,
    max_episode_steps: int | None = 252,
    verbose: int = 0,
    **ppo_kwargs,
):
    """在訓練段特徵上訓練並回傳一個 PPO model。

    訓練環境用 random_start=True + max_episode_steps，讓每個 episode 從不同日期
    起步、長度固定，增加樣本多樣性，避免只背下單一起點的軌跡。
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import set_random_seed

    set_random_seed(seed)
    env = SingleStockTradingEnv(
        train_features,
        feature_columns,
        window=window,
        random_start=True,
        max_episode_steps=max_episode_steps,
    )
    defaults = dict(n_steps=1024, batch_size=64, gamma=0.99, ent_coef=0.01)
    defaults.update(ppo_kwargs)
    model = PPO("MlpPolicy", env, seed=seed, verbose=verbose, **defaults)
    model.learn(total_timesteps=timesteps)
    return model


def _eval_split(name, features, feature_columns, model, window):
    """在一段資料上完整回測 PPO 與 buy&hold，印出報表。"""
    if len(features) <= window + 1:
        print(f"=== {name} ===\n  （資料太少，略過）")
        return
    env = SingleStockTradingEnv(features, feature_columns, window=window)
    stats = backtest.evaluate(env, model)
    print(backtest.format_report(f"{name}（PPO）", stats))
    print()


def _synthetic(n: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0004, 0.018, size=n)
    close = 100 * np.cumprod(1 + rets)
    high = close * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    volume = rng.integers(1_000, 50_000, n).astype(float)
    idx = pd.bdate_range("2016-01-01", periods=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(idx, name="date"),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="PPO 台股交易 agent 訓練（單股・只做多）")
    parser.add_argument("symbol", nargs="?", help="股票代號（省略則用合成資料）")
    parser.add_argument("--start", default="2016-01-01", help="資料起始日")
    parser.add_argument("--train-end", default=None, help="訓練段結束日 YYYY-MM-DD")
    parser.add_argument("--val-end", default=None, help="驗證段結束日 YYYY-MM-DD")
    parser.add_argument("--timesteps", type=int, default=50_000, help="PPO 訓練步數")
    parser.add_argument("--window", type=int, default=1, help="觀測回看天數")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default=None, help="訓練後把 model 存到這個路徑")
    parser.add_argument("--verbose", type=int, default=0)
    args = parser.parse_args(argv)

    if args.symbol:
        from stock_data import yfinance_source

        print(f"下載 {args.symbol} ...")
        df = yfinance_source.download(args.symbol, start=args.start)
        if df.empty:
            print("查無資料，改用合成資料")
            df = _synthetic()
    else:
        print("使用合成資料（免連網）")
        df = _synthetic()

    feat = dataset.build_features(df)
    if args.train_end and args.val_end:
        train_end, val_end = args.train_end, args.val_end
    else:  # 沒指定就用 60% / 20% / 20% 依時間切
        train_end = str(feat.index[int(len(feat) * 0.6)].date())
        val_end = str(feat.index[int(len(feat) * 0.8)].date())
    split = dataset.split_by_date(feat, train_end=train_end, val_end=val_end)

    scaler = dataset.Standardizer().fit(split.train)
    train = scaler.transform(split.train)
    val = scaler.transform(split.val)
    test = scaler.transform(split.test)
    print(
        f"特徵 {len(feat)} 筆　訓練 {len(train)}（≤{train_end}）/ "
        f"驗證 {len(val)}（≤{val_end}）/ 測試 {len(test)}"
    )
    print(f"訓練 PPO：timesteps={args.timesteps} seed={args.seed} ...\n")

    model = train_ppo(
        train,
        timesteps=args.timesteps,
        seed=args.seed,
        window=args.window,
        verbose=args.verbose,
    )

    _eval_split("訓練段", train, FEATURE_COLUMNS, model, args.window)
    _eval_split("驗證段", val, FEATURE_COLUMNS, model, args.window)
    _eval_split("測試段（樣本外，最重要）", test, FEATURE_COLUMNS, model, args.window)

    if args.save:
        model.save(args.save)
        print(f"model 已存到 {args.save}")

    print(
        "提醒：RL 做股票很容易在訓練段亮眼、樣本外崩。看『測試段』能不能穩定打贏 "
        "buy&hold（換不同 seed 多跑幾次），才算數。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
