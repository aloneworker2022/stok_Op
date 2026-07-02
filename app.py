#!/usr/bin/env python3
"""台股分析網頁版（Streamlit）。

在瀏覽器操作：下載/更新台股資料 → 計算技術指標與 K 線型態 → 互動式 K 線圖與訊號表。
Win10 啟動方式：

    pip install -r requirements.txt
    streamlit run app.py

之後瀏覽器會自動開啟 http://localhost:8501
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from stock_data import indicators, normalize_symbol, storage
from stock_data.updater import update_symbol
from webapp import charts

DATA_DIR = Path("data")

st.set_page_config(page_title="台股 AI 分析", page_icon="📈", layout="wide")


def _cached_symbols(source: str) -> list[str]:
    """列出 data/ 底下已下載、符合來源的股票代號。"""
    if not DATA_DIR.exists():
        return []
    suffix = f"_{source}.csv"
    return sorted(
        p.name[: -len(suffix)] for p in DATA_DIR.glob(f"*{suffix}")
        if not p.name.endswith("_features.csv")
    )


def sidebar() -> dict:
    """左側控制面板：選代號、來源、日期、下載選項。回傳目前設定。"""
    st.sidebar.header("⚙️ 設定")
    source = st.sidebar.selectbox("資料來源", ["yfinance", "twse", "finmind"], index=0)

    symbol = st.sidebar.text_input("股票代號", value="2330", help="例如 2330、2317、5483.TWO")
    cached = _cached_symbols(source)
    if cached:
        picked = st.sidebar.selectbox("或選已下載的", ["（手動輸入）", *cached])
        if picked != "（手動輸入）":
            symbol = picked

    today = pd.Timestamp.today().normalize()
    col1, col2 = st.sidebar.columns(2)
    start = col1.date_input("起始日期", value=(today - pd.Timedelta(days=730)).date())
    end = col2.date_input("結束日期", value=today.date())

    full = st.sidebar.checkbox("整段重抓（--full）", value=False, help="除權息後建議勾選重建還原股價")
    show_patterns = st.sidebar.checkbox("顯示 K 線型態", value=True)
    do_download = st.sidebar.button("⬇️ 下載 / 更新資料", type="primary", use_container_width=True)

    return {
        "source": source, "symbol": symbol.strip(),
        "start": pd.Timestamp(start), "end": pd.Timestamp(end),
        "full": full, "show_patterns": show_patterns, "do_download": do_download,
    }


def run_download(cfg: dict) -> None:
    """觸發下載並把過程訊息顯示在畫面上。"""
    if not cfg["symbol"]:
        st.sidebar.error("請先輸入股票代號")
        return
    logs: list[str] = []
    with st.spinner(f"下載 {cfg['symbol']} 中..."):
        try:
            result = update_symbol(
                cfg["symbol"], cfg["source"], cfg["start"], cfg["end"],
                DATA_DIR, cfg["full"], log=logs.append,
            )
        except Exception as exc:  # noqa: BLE001 - 顯示錯誤而非讓整頁崩潰
            st.sidebar.error(f"下載失敗：{exc}")
            return
    with st.sidebar.expander("下載紀錄", expanded=True):
        st.text("\n".join(logs) or "（無）")
    if result["status"] == "up_to_date":
        st.sidebar.info(f"已是最新（{result['total']} 筆）")
    else:
        st.sidebar.success(f"新增 {result['added']} 筆，共 {result['total']} 筆")


def load_features(symbol: str, source: str, show_patterns: bool):
    """讀取快取 CSV 並計算特徵；回傳 (原始 df, 特徵 df) 或 (None, None)。"""
    csv_path = DATA_DIR / f"{normalize_symbol(symbol)}_{source}.csv"
    df = storage.load(csv_path)
    if df.empty:
        return None, None
    feat = indicators.build_features(df, patterns=show_patterns)
    return df, feat


def main() -> None:
    st.title("📈 台股 AI 分析平台")
    st.caption("下載資料 → 技術指標與 K 線型態 → 互動圖表。TA-Lib 61 種型態全支援。")

    cfg = sidebar()
    if cfg["do_download"]:
        run_download(cfg)

    if not cfg["symbol"]:
        st.info("請在左側輸入股票代號並下載資料。")
        return

    df, feat = load_features(cfg["symbol"], cfg["source"], cfg["show_patterns"])
    if feat is None:
        st.warning(f"尚未有 {cfg['symbol']}（{cfg['source']}）的資料，請點左側「下載 / 更新資料」。")
        return

    # 關鍵數字
    last = feat.iloc[-1]
    prev = feat.iloc[-2] if len(feat) > 1 else last
    change = last["close"] - prev["close"]
    pct = (change / prev["close"] * 100) if prev["close"] else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("收盤", f"{last['close']:.2f}", f"{change:+.2f} ({pct:+.2f}%)")
    c2.metric("資料筆數", f"{len(feat)}")
    c3.metric("RSI12", f"{last.get('rsi12', float('nan')):.1f}")
    c4.metric("KD (K/D)", f"{last.get('kd_k', float('nan')):.0f} / {last.get('kd_d', float('nan')):.0f}")

    # 互動圖
    fig = charts.price_figure(feat, symbol=cfg["symbol"], show_patterns=cfg["show_patterns"])
    st.plotly_chart(fig, use_container_width=True)

    # 型態訊號表
    if cfg["show_patterns"]:
        st.subheader("🕯️ K 線型態訊號（近 30 筆）")
        signals = indicators.describe_patterns(feat)
        if signals.empty:
            st.write("區間內無明顯型態。")
        else:
            st.dataframe(signals.tail(30).iloc[::-1], use_container_width=True)

    # 特徵資料 + 下載
    with st.expander("📄 特徵資料（表格 / 下載 CSV）"):
        st.dataframe(feat.tail(200), use_container_width=True)
        st.download_button(
            "下載完整特徵 CSV",
            feat.to_csv(encoding="utf-8-sig"),
            file_name=f"{normalize_symbol(cfg['symbol'])}_{cfg['source']}_features.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
