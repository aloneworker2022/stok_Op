"""強化學習 agent：PPO 訓練、回測與績效指標。

注意：train.py 需要 stable-baselines3 / torch；metrics.py 與 backtest.py 不需要，
所以這裡不在套件層級匯入 train，torch 由 train.py 內部延遲匯入。
"""

from agents import backtest, metrics

__all__ = ["backtest", "metrics"]
