"""績效指標測試（用已知數列驗證正確性）。"""

from __future__ import annotations

import numpy as np

from agents import metrics


def test_total_return_compounds():
    r = np.array([0.1, 0.1])
    assert np.isclose(metrics.total_return(r), 0.21)  # 1.1 * 1.1 - 1


def test_equity_curve_shape_and_values():
    curve = metrics.equity_curve(np.array([0.1, -0.5]))
    np.testing.assert_allclose(curve, [1.0, 1.1, 0.55])


def test_max_drawdown_known_case():
    # 漲到 1.2 再跌到 0.9：最大回撤 = (1.2 - 0.9)/1.2 = 0.25
    r = np.array([0.2, -0.25])
    assert np.isclose(metrics.max_drawdown(r), 0.25)


def test_max_drawdown_monotonic_up_is_zero():
    r = np.array([0.01, 0.02, 0.03])
    assert metrics.max_drawdown(r) == 0.0


def test_sharpe_zero_variance_is_zero():
    assert metrics.sharpe(np.array([0.01, 0.01, 0.01])) == 0.0


def test_sharpe_sign_follows_mean():
    good = metrics.sharpe(np.array([0.01, 0.02, 0.015, 0.005]))
    bad = metrics.sharpe(np.array([-0.01, -0.02, -0.015, -0.005]))
    assert good > 0 > bad


def test_summarize_counts_trades_and_exposure():
    # 部位 0->1->1->0：進場、出場共 2 次換手；持倉比例 = 2/4
    positions = np.array([1, 1, 0, 0])
    step_returns = np.array([0.0, 0.0, 0.0, 0.0])
    stats = metrics.summarize(step_returns, positions)
    assert stats["num_trades"] == 2
    assert np.isclose(stats["exposure"], 0.5)
    assert stats["steps"] == 4
