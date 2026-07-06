"""交易環境測試：Gym 介面、成本、與 buy&hold 基準的一致性。"""

from __future__ import annotations

import numpy as np

from envs.trading_env import (
    FEE_RATE,
    TAX_RATE,
    SingleStockTradingEnv,
    buy_and_hold_net_worth,
)
from features import dataset
from features.dataset import FEATURE_COLUMNS


def _make_env(ohlcv, **kwargs):
    feat = dataset.build_features(ohlcv)
    return SingleStockTradingEnv(feat, FEATURE_COLUMNS, **kwargs), feat


def _run(env, policy):
    obs, _ = env.reset()
    done = False
    info = {}
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
    return info["net_worth"]


def test_observation_matches_space(ohlcv):
    env, _ = _make_env(ohlcv, window=3)
    obs, _ = env.reset()
    assert env.observation_space.contains(obs)
    assert obs.shape == (len(FEATURE_COLUMNS) * 3 + 1,)


def test_all_cash_keeps_net_worth(ohlcv):
    """一直空手：不進場、無成本，淨值恆為 1。"""
    env, _ = _make_env(ohlcv)
    final = _run(env, lambda obs: 0)
    assert final == 1.0


def test_all_long_matches_buy_and_hold(ohlcv):
    """一直滿倉 = 第一天買進抱到底，應與 buy&hold 基準相符。"""
    env, feat = _make_env(ohlcv)
    final = _run(env, lambda obs: 1)
    expected = buy_and_hold_net_worth(feat)
    np.testing.assert_allclose(final, expected, rtol=1e-9)


def test_single_trade_cost_applied(ohlcv):
    """第一步買進、之後抱著：第一步淨值應正好被扣掉買進手續費。"""
    env, _ = _make_env(ohlcv)
    env.reset()
    _, _, _, _, info = env.step(1)  # 空手 -> 滿倉
    assert np.isclose(info["cost"], FEE_RATE)


def test_sell_cost_includes_tax(ohlcv):
    """賣出時成本應含證交稅。"""
    env, _ = _make_env(ohlcv)
    env.reset()
    env.step(1)                     # 買進
    _, _, _, _, info = env.step(0)  # 賣出
    assert np.isclose(info["cost"], FEE_RATE + TAX_RATE)


def test_episode_length(ohlcv):
    """一個 episode 的步數應為 資料筆數 - window。"""
    env, feat = _make_env(ohlcv, window=1)
    obs, _ = env.reset()
    steps = 0
    done = False
    while not done:
        _, _, terminated, truncated, _ = env.step(1)
        steps += 1
        done = terminated or truncated
    assert steps == len(feat) - 1


def test_random_start_is_reproducible(ohlcv):
    """同一個 seed 的隨機起點應可重現，不同 seed 通常不同。"""
    env, _ = _make_env(ohlcv, random_start=True)
    env.reset(seed=123)
    t_a = env._t
    env.reset(seed=123)
    t_b = env._t
    assert t_a == t_b
    starts = {env.reset(seed=s)[0] is not None and env._t for s in range(20)}
    assert len(starts) > 1  # 至少有出現不同起點


def test_max_episode_steps_limits_length(ohlcv):
    env, _ = _make_env(ohlcv, random_start=False, max_episode_steps=10)
    env.reset()
    steps = 0
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(1)
        steps += 1
        done = term or trunc
    assert steps == 10


def test_all_long_unchanged_by_new_defaults(ohlcv):
    """新參數預設關閉：一直滿倉仍等於 buy&hold（回歸保護）。"""
    env, feat = _make_env(ohlcv)
    final = _run(env, lambda obs: 1)
    np.testing.assert_allclose(final, buy_and_hold_net_worth(feat), rtol=1e-9)


def test_action_validation(ohlcv):
    env, _ = _make_env(ohlcv)
    env.reset()
    try:
        env.step(5)
    except ValueError:
        pass
    else:
        raise AssertionError("非法動作應丟 ValueError")
