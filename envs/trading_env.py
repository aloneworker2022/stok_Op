"""單股・只做多的強化學習交易環境（Gymnasium 介面）。

設計取捨（都是為了讓回測結果「可信」而非「漂亮」）：

- **動作**：Discrete(2)，0 = 空手（持有現金）、1 = 滿倉做多。代表「明天想持有的目標部位」。
- **時序**：在第 t 天收盤依觀測值決定部位，賺 t → t+1 的漲跌，杜絕前視偏誤。
- **交易成本（台股）**：買進手續費 0.1425%、賣出手續費 0.1425% + 證交稅 0.3%。
  不模擬成本的策略在含成本後幾乎必虧，所以成本一定要進 reward。
- **獎勵**：當日投組淨報酬取對數 log(1 + r)，複利下較穩定；成本已內含，
  另可加 turnover_penalty 進一步抑制頻繁進出。

觀測值 = 最近 window 天的特徵（攤平）+ 目前部位，全部為 float32。
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

# 台股預設交易成本
FEE_RATE = 0.001425   # 手續費（買、賣各一次）
TAX_RATE = 0.003      # 證交稅（僅賣出）


class SingleStockTradingEnv(gym.Env):
    """單一個股、只做多、部位為 {0, 1} 的交易環境。

    參數
    ----
    features : DataFrame
        build_features() 的輸出（含 FEATURE_COLUMNS + close + ret_fwd）。
        通常已用 Standardizer 正規化過特徵欄位。
    feature_columns : list[str]
        要放進 observation 的特徵欄位。
    window : int
        觀測回看天數（預設 1；指標本身已含歷史，通常不需太大）。
    fee_rate / tax_rate : float
        交易成本；買進收 fee_rate，賣出收 fee_rate + tax_rate。
    fee_discount : float
        券商手續費折讓（例如 0.6 折 = 0.6）；預設 1.0（不打折）。
    turnover_penalty : float
        每單位換手額外扣的獎勵（預設 0，成本已由 fee/tax 反映）。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        features: pd.DataFrame,
        feature_columns: list[str],
        window: int = 1,
        fee_rate: float = FEE_RATE,
        tax_rate: float = TAX_RATE,
        fee_discount: float = 1.0,
        turnover_penalty: float = 0.0,
        random_start: bool = False,
        max_episode_steps: int | None = None,
    ):
        super().__init__()
        if window < 1:
            raise ValueError("window 至少為 1")
        if len(features) <= window:
            raise ValueError("資料筆數必須大於 window")

        self.feature_columns = list(feature_columns)
        self.window = window
        self.fee_rate = fee_rate * fee_discount
        self.tax_rate = tax_rate
        self.turnover_penalty = turnover_penalty
        # 訓練用：每個 episode 從隨機日期起步、可限制長度，增加 rollout 多樣性、
        # 避免只記住單一起點。評估／回測時關掉（預設），完整走一遍。
        self.random_start = random_start
        self.max_episode_steps = max_episode_steps

        # 拆成 numpy 讓 step 更快；ret_fwd 只用於算 reward，不進 observation
        self._feat = features[self.feature_columns].to_numpy(dtype=np.float32)
        self._ret_fwd = features["ret_fwd"].to_numpy(dtype=np.float64)
        self._n = len(features)
        self._index = features.index

        n_features = len(self.feature_columns) * window + 1  # +1 為目前部位
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_features,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)  # 0=空手, 1=滿倉

        self._t = 0
        self.position = 0
        self.net_worth = 1.0

    # ------------------------------------------------------------------ #
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        first = self.window - 1        # 第一個能湊滿 window 的位置
        last_startable = self._n - 2   # 至少要能走一步（最後一天沒有明日報酬）
        if self.random_start and last_startable > first:
            self._t = int(self.np_random.integers(first, last_startable + 1))
        else:
            self._t = first
        # 這個 episode 的結束界線（走到最後一天，或達到 max_episode_steps）
        self._episode_end = self._n - 1
        if self.max_episode_steps is not None:
            self._episode_end = min(self._episode_end, self._t + self.max_episode_steps)
        self.position = 0
        self.net_worth = 1.0
        return self._obs(), {"net_worth": self.net_worth, "position": self.position}

    def step(self, action: int):
        action = int(action)
        if action not in (0, 1):
            raise ValueError(f"動作只能是 0 或 1，收到 {action}")

        # 依動作調整部位，計算交易成本
        trade = action - self.position
        cost = 0.0
        if trade > 0:            # 買進
            cost = self.fee_rate * trade
        elif trade < 0:          # 賣出
            cost = (self.fee_rate + self.tax_rate) * (-trade)
        cost += self.turnover_penalty * abs(trade)
        self.position = action

        # 賺 t → t+1 的報酬（用未正規化的真實 ret_fwd）
        market_ret = self._ret_fwd[self._t]
        if not np.isfinite(market_ret):
            market_ret = 0.0
        port_ret = self.position * market_ret - cost
        self.net_worth *= 1.0 + port_ret

        # log 報酬當獎勵；淨值理論上不會歸零，仍做防呆
        reward = float(np.log(max(1.0 + port_ret, 1e-8)))

        self._t += 1
        terminated = False
        truncated = self._t >= self._episode_end  # 走到 episode 界線（最後一天或步數上限）
        # 此時 _t 一定 <= n-1，_obs() 永遠合法，且能反映實際所在位置
        obs = self._obs()
        info = {
            "net_worth": self.net_worth,
            "position": self.position,
            "cost": cost,
            "market_ret": market_ret,
            "date": self._index[min(self._t, self._n - 1)],
        }
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    def _obs(self) -> np.ndarray:
        window_feat = self._feat[self._t - self.window + 1 : self._t + 1].reshape(-1)
        return np.concatenate([window_feat, [np.float32(self.position)]]).astype(np.float32)


def buy_and_hold_net_worth(features: pd.DataFrame, window: int = 1) -> float:
    """基準線：第一天買進、抱到最後的最終淨值（以持股市值計）。

    與環境「一直滿倉」的行為一致：淨值一律以當前持股市值（mark-to-market）計，
    成本只在真的成交時收取，所以只扣一次進場買進手續費、不含期末平倉的賣出成本。
    時間軸同環境（從第 window-1 天起、賺到倒數第二天的明日報酬）。
    """
    rets = features["ret_fwd"].to_numpy(dtype=np.float64)[window - 1 : len(features) - 1]
    rets = np.where(np.isfinite(rets), rets, 0.0)
    if len(rets) == 0:
        return 1.0
    # 與環境每步 port_ret = 報酬 - 成本 的模型一致：進場成本從第一天報酬扣掉
    rets = rets.copy()
    rets[0] -= FEE_RATE
    return float(np.prod(1.0 + rets))
