# stok_Op — 台股 AI 分析專案

股票分析 / AI 學習 / 技術分析專案。第一步：**台股資料下載模組**。

## 台股資料來源比較

| 資料來源 | 費用 | 優點 | 缺點 |
|---|---|---|---|
| **yfinance**（Yahoo Finance） | 免費 | 簡單好用、長期歷史資料、可拿還原股價、全球市場通用 | 非官方 API，偶爾限流；冷門台股資料品質較差 |
| **TWSE 證交所官方 API** | 免費 | 官方資料最準確、不需註冊 | 一次只能抓一個月、只有上市股、IP 限流嚴格 |
| **FinMind** | 免費（有額度） | 台股資料最齊全：股價、三大法人、融資融券、財報、月營收等 50+ 資料集，做 AI 特徵超好用 | 免費版有請求次數限制，需註冊 token 提高額度 |
| **twstock** | 免費 | 台股專用、包好證交所/櫃買 API、附即時報價 | 更新頻率低、功能較陽春 |
| **TEJ / XQ / 永豐 Shioaji** | 付費/開戶 | 機構級資料品質、tick 級資料、可下單 | 要花錢或開戶 |

**建議策略**：日常 K 線用 `yfinance`（快），AI 特徵工程（法人籌碼、財報、營收）用 `FinMind`，需要核對官方數字時用 `TWSE API`。本專案三種都已支援。

## 安裝

```bash
pip install -r requirements.txt
```

## 使用方式

```bash
# 用 yfinance 下載台積電、鴻海日線（預設來源），存到 data/
python download.py 2330 2317 --start 2021-01-01

# 上櫃股票加 .TWO 後綴（yfinance 來源沒加也會自動嘗試）
python download.py 5483.TWO --start 2023-01-01

# 改用證交所官方 API（逐月抓、速度較慢）
python download.py 2330 --source twse --start 2026-01-01

# 改用 FinMind（建議先註冊取得 token：export FINMIND_TOKEN=你的token）
python download.py 2330 --source finmind --start 2021-01-01
```

輸出為 CSV，存在 `data/` 下，例如 `data/2330_yfinance.csv`，欄位統一為：

```
date, open, high, low, close, volume [, turnover, transactions]
```

也可以在 Python 程式中直接使用：

```python
from stock_data import yfinance_source, finmind_source

df = yfinance_source.download("2330", start="2021-01-01")

# FinMind 也能抓三大法人買賣超等籌碼資料
chips = finmind_source.download(
    "2330", start="2024-01-01",
    dataset="TaiwanStockInstitutionalInvestorsBuySell",
)
```

## 專案結構

```
stock_data/
├── symbols.py          # 台股代號處理（.TW / .TWO）
├── yfinance_source.py  # Yahoo Finance 來源
├── twse_source.py      # 證交所官方 API 來源
└── finmind_source.py   # FinMind 來源
download.py             # CLI 入口
```

## 下一步規劃

1. 增量更新（只補下載缺少的日期）與本地快取（SQLite / Parquet）
2. 技術指標計算（MA、KD、RSI、MACD、布林通道）
3. AI 模型訓練資料集產生（特徵工程 + 標籤）
