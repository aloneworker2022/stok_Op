"""用 Plotly 建立 K 線圖與技術指標副圖。

輸入為 indicators.build_features() 產出的特徵 DataFrame（含 open/high/low/close/
volume 與各項指標、cdl_ 型態欄位）。所有函式為純函式、只回傳 Figure，方便測試。
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from stock_data import indicators

# 均線疊圖用的顏色（對應 indicators.MA_PERIODS）
_MA_COLORS = {5: "#f6c744", 10: "#ff8c42", 20: "#4c9aff", 60: "#c46bff"}
_UP, _DOWN = "#e3554e", "#2fa85a"  # 台股慣例：紅漲綠跌


def price_figure(feat: pd.DataFrame, symbol: str = "", show_patterns: bool = True) -> go.Figure:
    """建立多列子圖：K 線(+均線+布林+型態) / 成交量 / KD / RSI / MACD。"""
    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.44, 0.12, 0.15, 0.14, 0.15],
        subplot_titles=("K 線 / 均線 / 布林通道", "成交量", "KD", "RSI", "MACD"),
    )

    # --- 第 1 列：K 線 ---
    fig.add_trace(go.Candlestick(
        x=feat.index, open=feat["open"], high=feat["high"], low=feat["low"], close=feat["close"],
        name="K 線", increasing_line_color=_UP, decreasing_line_color=_DOWN,
    ), row=1, col=1)

    for period, color in _MA_COLORS.items():
        col = f"ma{period}"
        if col in feat:
            fig.add_trace(go.Scatter(
                x=feat.index, y=feat[col], name=f"MA{period}",
                line=dict(color=color, width=1),
            ), row=1, col=1)

    if {"bb_upper", "bb_lower"} <= set(feat.columns):
        fig.add_trace(go.Scatter(
            x=feat.index, y=feat["bb_upper"], name="布林上軌",
            line=dict(color="#9aa5b1", width=1, dash="dot"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=feat.index, y=feat["bb_lower"], name="布林下軌",
            line=dict(color="#9aa5b1", width=1, dash="dot"),
            fill="tonexty", fillcolor="rgba(154,165,177,0.10)",
        ), row=1, col=1)

    if show_patterns:
        _add_pattern_markers(fig, feat)

    # --- 第 2 列：成交量 ---
    if "volume" in feat:
        vol_colors = [
            _UP if c >= o else _DOWN for o, c in zip(feat["open"], feat["close"])
        ]
        fig.add_trace(go.Bar(
            x=feat.index, y=feat["volume"], name="成交量",
            marker_color=vol_colors, opacity=0.6,
        ), row=2, col=1)

    # --- 第 3 列：KD ---
    for col, name, color in (("kd_k", "K", "#4c9aff"), ("kd_d", "D", "#ff8c42")):
        if col in feat:
            fig.add_trace(go.Scatter(
                x=feat.index, y=feat[col], name=name, line=dict(color=color, width=1),
            ), row=3, col=1)

    # --- 第 4 列：RSI ---
    if "rsi12" in feat:
        fig.add_trace(go.Scatter(
            x=feat.index, y=feat["rsi12"], name="RSI12", line=dict(color="#c46bff", width=1),
        ), row=4, col=1)
        for level in (30, 70):
            fig.add_hline(y=level, line=dict(color="#9aa5b1", width=1, dash="dot"), row=4, col=1)

    # --- 第 5 列：MACD ---
    if {"macd", "macd_signal", "macd_hist"} <= set(feat.columns):
        hist_colors = [_UP if v >= 0 else _DOWN for v in feat["macd_hist"]]
        fig.add_trace(go.Bar(
            x=feat.index, y=feat["macd_hist"], name="MACD 柱", marker_color=hist_colors, opacity=0.5,
        ), row=5, col=1)
        fig.add_trace(go.Scatter(
            x=feat.index, y=feat["macd"], name="DIF", line=dict(color="#4c9aff", width=1),
        ), row=5, col=1)
        fig.add_trace(go.Scatter(
            x=feat.index, y=feat["macd_signal"], name="MACD", line=dict(color="#ff8c42", width=1),
        ), row=5, col=1)

    title = f"{symbol} 技術分析" if symbol else "技術分析"
    fig.update_layout(
        title=title, height=900, hovermode="x unified",
        xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.02, yanchor="bottom"),
        margin=dict(l=40, r=20, t=60, b=20),
    )
    # 隱藏週末/非交易日的空隙，讓 K 線連續
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def _add_pattern_markers(fig: go.Figure, feat: pd.DataFrame) -> None:
    """在 K 線上標記出現的型態：看漲於低點下方（▲）、看跌於高點上方（▼）。"""
    try:
        signals = indicators.describe_patterns(feat)
    except ValueError:
        return  # 沒有型態欄位就跳過
    if signals.empty:
        return

    span = float(feat["high"].max() - feat["low"].min()) or 1.0
    offset = span * 0.02
    for direction, symbol_marker, color, y_shift in (
        ("看漲", "triangle-up", _UP, -offset),
        ("看跌", "triangle-down", _DOWN, offset),
    ):
        rows = signals[signals["direction"] == direction]
        if rows.empty:
            continue
        xs = list(rows.index)
        if direction == "看漲":
            ys = [feat.loc[d, "low"] + y_shift for d in xs]
        else:
            ys = [feat.loc[d, "high"] + y_shift for d in xs]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name=f"型態（{direction}）",
            marker=dict(symbol=symbol_marker, size=9, color=color),
            text=list(rows["patterns"]), hovertemplate="%{x|%Y-%m-%d}<br>%{text}<extra></extra>",
        ), row=1, col=1)
