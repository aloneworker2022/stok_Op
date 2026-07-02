#!/usr/bin/env python3
"""台股 AI 特徵資料集產生器（Streamlit 網頁版）。

用途：在瀏覽器設定技術指標參數（MA/EMA/RSI/KD/MACD/布林/ATR）與要納入的
K 線型態，一鍵產生給 AI 使用的特徵資料集（*_features.csv），並在網頁上檢視資料。
不畫線圖——專注在「設定參數 → 產資料集 → 看資料 → 下載 CSV」。

Win10 啟動方式：

    pip install -r requirements.txt
    streamlit run app.py

瀏覽器會自動開啟 http://localhost:8501
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from stock_data import indicators, normalize_symbol, storage
from stock_data.updater import update_symbol

DATA_DIR = Path("data")
MA_OPTIONS = [5, 10, 15, 20, 30, 40, 50, 60, 120, 240]
RSI_OPTIONS = [5, 6, 9, 12, 14, 24]

st.set_page_config(page_title="台股 AI 特徵資料集", page_icon="🧮", layout="wide")


def _cached_symbols(source: str) -> list[str]:
    """列出 data/ 底下已下載、符合來源的股票代號。"""
    if not DATA_DIR.exists():
        return []
    suffix = f"_{source}.csv"
    return sorted(
        p.name[: -len(suffix)] for p in DATA_DIR.glob(f"*{suffix}")
        if not p.name.endswith("_features.csv")
    )


def data_panel() -> dict:
    """資料來源／代號／日期／下載。回傳目前設定。"""
    st.sidebar.header("📥 資料")
    source = st.sidebar.selectbox("資料來源", ["yfinance", "twse", "finmind"], index=0)
    symbol = st.sidebar.text_input("股票代號", value="2330", help="例如 2330、2317、5483.TWO")
    cached = _cached_symbols(source)
    if cached:
        picked = st.sidebar.selectbox("或選已下載的", ["（手動輸入）", *cached])
        if picked != "（手動輸入）":
            symbol = picked

    today = pd.Timestamp.today().normalize()
    c1, c2 = st.sidebar.columns(2)
    start = c1.date_input("起始日期", value=(today - pd.Timedelta(days=1095)).date())
    end = c2.date_input("結束日期", value=today.date())
    full = st.sidebar.checkbox("整段重抓（--full）", value=False, help="除權息後建議勾選重建還原股價")
    do_download = st.sidebar.button("⬇️ 下載 / 更新資料", type="primary", use_container_width=True)

    return {
        "source": source, "symbol": symbol.strip(),
        "start": pd.Timestamp(start), "end": pd.Timestamp(end),
        "full": full, "do_download": do_download,
    }


def config_panel() -> indicators.FeatureConfig:
    """指標參數 + K 線型態挑選，回傳 FeatureConfig。"""
    st.sidebar.header("⚙️ 技術指標參數")
    ma = st.sidebar.multiselect("MA 均線週期", MA_OPTIONS, default=[5, 20, 60])
    add_ema = st.sidebar.checkbox("同時計算 EMA（用同一組週期）", value=False)
    rsi = st.sidebar.multiselect("RSI 週期", RSI_OPTIONS, default=[6, 12, 24])

    st.sidebar.markdown("**KD（隨機指標）**")
    kd_fast = st.sidebar.slider("KD 週期（RSV）", 4, 60, 9)
    kd_smooth = st.sidebar.slider("KD 平滑", 1, 10, 3)

    with st.sidebar.expander("MACD / 布林 / ATR 進階"):
        macd_fast = st.number_input("MACD 快線", 2, 50, 12)
        macd_slow = st.number_input("MACD 慢線", 3, 100, 26)
        macd_signal = st.number_input("MACD 訊號", 2, 50, 9)
        bb_period = st.number_input("布林週期", 5, 120, 20)
        bb_std = st.number_input("布林標準差倍數", 1.0, 4.0, 2.0, step=0.5)
        atr_period = st.number_input("ATR 週期（0=不算）", 0, 60, 14)

    st.sidebar.header("🕯️ K 線型態")
    opts = indicators.pattern_options()
    zh = dict(opts)
    all_names = [f for f, _ in opts]
    select_all = st.sidebar.checkbox(f"全選（{len(all_names)} 種）", value=False)
    if select_all:
        chosen = tuple(all_names)
        st.sidebar.caption("已全選 61 種型態")
    else:
        chosen = tuple(st.sidebar.multiselect(
            "選擇要納入的型態", all_names,
            default=list(indicators.DEFAULT_PATTERNS),
            format_func=lambda f: zh.get(f, f),
        ))

    return indicators.FeatureConfig(
        ma_periods=tuple(sorted(ma)),
        ema_periods=tuple(sorted(ma)) if add_ema else (),
        rsi_periods=tuple(sorted(rsi)),
        kd=(kd_fast, kd_smooth, kd_smooth),
        macd=(int(macd_fast), int(macd_slow), int(macd_signal)),
        bb=(int(bb_period), float(bb_std)),
        atr_period=int(atr_period),
        patterns=chosen,
    )


def run_download(cfg: dict) -> None:
    """觸發下載並把過程訊息顯示在側欄。"""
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
    msg = f"新增 {result['added']} 筆，共 {result['total']} 筆" if result["status"] == "updated" \
        else f"已是最新（{result['total']} 筆）"
    st.sidebar.success(msg)


def pattern_summary(feat: pd.DataFrame, config: indicators.FeatureConfig) -> pd.DataFrame:
    """統計每個選定型態在區間內出現的看漲/看跌次數。"""
    rows = []
    for name in (config.patterns or indicators.all_patterns()):
        col = config.pattern_prefix + name[len("CDL"):].lower()
        if col not in feat:
            continue
        s = feat[col]
        bull, bear = int((s > 0).sum()), int((s < 0).sum())
        if bull or bear:
            rows.append({
                "型態": indicators.PATTERN_ZH.get(name, name),
                "看漲次數": bull, "看跌次數": bear, "合計": bull + bear,
            })
    df = pd.DataFrame(rows)
    return df.sort_values("合計", ascending=False).reset_index(drop=True) if not df.empty else df


def main() -> None:
    st.title("🧮 台股 AI 特徵資料集產生器")
    st.caption("設定技術指標參數與 K 線型態 → 產生 *_features.csv → 檢視 / 下載資料。")

    cfg = data_panel()
    config = config_panel()
    if cfg["do_download"]:
        run_download(cfg)

    if not cfg["symbol"]:
        st.info("請在左側輸入股票代號並下載資料。")
        return

    csv_path = DATA_DIR / f"{normalize_symbol(cfg['symbol'])}_{cfg['source']}.csv"
    raw = storage.load(csv_path)
    if raw.empty:
        st.warning(f"尚未有 {cfg['symbol']}（{cfg['source']}）的資料，請點左側「下載 / 更新資料」。")
        return

    feat = indicators.build_features(raw, config)
    pattern_cols = [c for c in feat.columns if c.startswith(config.pattern_prefix)]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("資料筆數", f"{len(feat)}")
    c2.metric("總欄位數", f"{feat.shape[1]}")
    c3.metric("指標欄位", f"{feat.shape[1] - len(pattern_cols) - 5}")
    c4.metric("型態欄位", f"{len(pattern_cols)}")

    st.download_button(
        "⬇️ 下載特徵資料集 CSV", feat.to_csv(encoding="utf-8-sig"),
        file_name=f"{normalize_symbol(cfg['symbol'])}_{cfg['source']}_features.csv",
        mime="text/csv", type="primary",
    )

    tab_data, tab_pat = st.tabs(["📄 特徵資料", "🕯️ 型態統計"])
    with tab_data:
        n = st.slider("顯示最近幾筆", 50, min(2000, len(feat)) if len(feat) > 50 else 50,
                      min(300, len(feat)))
        st.dataframe(feat.tail(n).iloc[::-1], use_container_width=True)
    with tab_pat:
        if pattern_cols:
            summary = pattern_summary(feat, config)
            if summary.empty:
                st.write("選定的型態在此區間內都沒有出現。")
            else:
                st.dataframe(summary, use_container_width=True, hide_index=True)
        else:
            st.write("未選任何 K 線型態。")


if __name__ == "__main__":
    main()
