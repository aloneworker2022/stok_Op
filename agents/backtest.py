"""在交易環境上回測一個策略（或 PPO model），輸出淨值序列與績效指標。

回測一律完整走一遍（環境需以 random_start=False 建立），並和 buy&hold 對照——
打不贏基準的策略沒有意義。
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from agents import metrics
from envs.trading_env import SingleStockTradingEnv, buy_and_hold_net_worth


def _as_policy(model_or_fn) -> Callable[[np.ndarray], int]:
    """把 SB3 model（有 .predict）或純函式統一成 obs -> action。"""
    if hasattr(model_or_fn, "predict"):
        def policy(obs):
            action, _ = model_or_fn.predict(obs, deterministic=True)
            return int(action)
        return policy
    return model_or_fn


def run(env: SingleStockTradingEnv, model_or_fn) -> dict:
    """跑完一個 episode，回傳每步的淨值、報酬、部位與日期。"""
    policy = _as_policy(model_or_fn)
    obs, _ = env.reset()
    net_worths, positions, dates = [], [], []
    prev_nw = env.net_worth  # 1.0
    step_returns = []
    done = False
    while not done:
        action = policy(obs)
        obs, _, terminated, truncated, info = env.step(action)
        nw = info["net_worth"]
        step_returns.append(nw / prev_nw - 1.0)
        prev_nw = nw
        net_worths.append(nw)
        positions.append(info["position"])
        dates.append(info["date"])
        done = terminated or truncated
    return {
        "step_returns": np.asarray(step_returns, dtype=np.float64),
        "net_worths": np.asarray(net_worths, dtype=np.float64),
        "positions": np.asarray(positions, dtype=np.int64),
        "dates": pd.DatetimeIndex(dates),
    }


def evaluate(env: SingleStockTradingEnv, model_or_fn, periods_per_year: int = 252) -> dict:
    """回測並整理成績效指標字典，附上 buy&hold 對照與超額報酬。"""
    result = run(env, model_or_fn)
    stats = metrics.summarize(
        result["step_returns"], result["positions"], periods_per_year
    )
    bh_final = buy_and_hold_net_worth(
        _rebuild_features(env), window=env.window
    )
    stats["buy_hold_net_worth"] = bh_final
    stats["excess_vs_buy_hold"] = stats["final_net_worth"] - bh_final
    return stats


def _rebuild_features(env: SingleStockTradingEnv) -> pd.DataFrame:
    """從環境內部還原一份含 ret_fwd 的 DataFrame，供 buy&hold 基準使用。"""
    return pd.DataFrame({"ret_fwd": env._ret_fwd}, index=env._index)


def format_report(name: str, stats: dict) -> str:
    """把指標字典排成一行行的可讀報表。"""
    lines = [
        f"=== {name} ===",
        f"  最終淨值      : {stats['final_net_worth']:.4f}"
        f"（總報酬 {stats['total_return'] * 100:+.2f}%）",
        f"  年化報酬      : {stats['annual_return'] * 100:+.2f}%",
        f"  夏普值        : {stats['sharpe']:.2f}",
        f"  最大回撤      : {stats['max_drawdown'] * 100:.2f}%",
    ]
    if "num_trades" in stats:
        lines.append(
            f"  換手次數      : {stats['num_trades']}　持倉比例 {stats['exposure'] * 100:.1f}%"
        )
    if "buy_hold_net_worth" in stats:
        lines.append(
            f"  buy&hold 淨值 : {stats['buy_hold_net_worth']:.4f}"
            f"（超額 {stats['excess_vs_buy_hold'] * 100:+.2f}%）"
        )
    return "\n".join(lines)
