"""交易績效指標（純函式，方便測試）。

輸入多為「每步的投組報酬率序列」或「淨值曲線」。年化用每年 252 個交易日換算。
"""

from __future__ import annotations

import numpy as np

TRADING_DAYS = 252


def equity_curve(step_returns: np.ndarray, initial: float = 1.0) -> np.ndarray:
    """由每步報酬率算累積淨值曲線（含起始點，長度 = len(returns)+1）。"""
    step_returns = np.asarray(step_returns, dtype=np.float64)
    curve = initial * np.cumprod(1.0 + step_returns)
    return np.concatenate([[initial], curve])


def total_return(step_returns: np.ndarray) -> float:
    """整段總報酬率（例如 0.23 = +23%）。"""
    step_returns = np.asarray(step_returns, dtype=np.float64)
    return float(np.prod(1.0 + step_returns) - 1.0)


def annualized_return(step_returns: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    """年化報酬率（幾何）。"""
    step_returns = np.asarray(step_returns, dtype=np.float64)
    n = len(step_returns)
    if n == 0:
        return 0.0
    growth = np.prod(1.0 + step_returns)
    if growth <= 0:
        return -1.0
    return float(growth ** (periods_per_year / n) - 1.0)


def sharpe(step_returns: np.ndarray, periods_per_year: int = TRADING_DAYS) -> float:
    """年化夏普值（無風險利率設 0）。報酬全為 0 或無波動時回傳 0。"""
    step_returns = np.asarray(step_returns, dtype=np.float64)
    if len(step_returns) < 2:
        return 0.0
    std = step_returns.std(ddof=1)
    if std == 0:
        return 0.0
    return float(step_returns.mean() / std * np.sqrt(periods_per_year))


def max_drawdown(step_returns: np.ndarray) -> float:
    """最大回撤（正值，例如 0.15 = 從高點最深跌 15%）。"""
    curve = equity_curve(step_returns)
    peak = np.maximum.accumulate(curve)
    drawdown = (curve - peak) / peak
    return float(-drawdown.min())


def summarize(
    step_returns: np.ndarray,
    positions: np.ndarray | None = None,
    periods_per_year: int = TRADING_DAYS,
) -> dict:
    """把一段交易結果整理成常用指標字典。

    positions 為每步結束後的部位序列（0/1），用來算換手次數與持倉比例。
    """
    step_returns = np.asarray(step_returns, dtype=np.float64)
    result = {
        "total_return": total_return(step_returns),
        "annual_return": annualized_return(step_returns, periods_per_year),
        "sharpe": sharpe(step_returns, periods_per_year),
        "max_drawdown": max_drawdown(step_returns),
        "final_net_worth": float(np.prod(1.0 + step_returns)),
        "steps": int(len(step_returns)),
    }
    if positions is not None:
        positions = np.asarray(positions)
        # 換手次數：部位變動的次數（含第一次進場）
        changes = int(np.count_nonzero(np.diff(positions, prepend=0)))
        result["num_trades"] = changes
        result["exposure"] = float(np.mean(positions)) if len(positions) else 0.0
    return result
