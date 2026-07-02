# stok_Op — 台股 AI 分析專案

股票分析 / AI 學習 / 技術分析專案。已完成：**資料下載** → **技術指標 / K 線型態** → **網頁版操作介面**。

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

# 之後每天重跑同樣指令即可「增量更新」：只補缺少的日期，不重抓已有的
python download.py 2330 2317 --start 2021-01-01

# 把 --start 提早會自動往前補歷史資料
python download.py 2330 --start 2015-01-01

# 除權息後建議整段重抓（還原股價整段會變）
python download.py 2330 --start 2021-01-01 --full

# 上櫃股票加 .TWO 後綴（yfinance 來源沒加也會自動嘗試，並記住結果）
python download.py 5483.TWO --start 2023-01-01

# 改用證交所官方 API（逐月抓、速度較慢）
python download.py 2330 --source twse --start 2026-01-01

# 改用 FinMind（建議先註冊取得 token：export FINMIND_TOKEN=你的token）
python download.py 2330 --source finmind --start 2021-01-01
```

### 增量更新原理

每個 CSV 旁有一個 `.meta.json`（例如 `data/2330_yfinance.meta.json`）記錄：

- **已涵蓋的日期範圍**：「涵蓋」不等於「有資料」——連假、週末抓過一次確認沒資料後就不會再重抓。更新時只下載涵蓋範圍之外的區段（往前補歷史、往後補新資料），合併去重後存回。涵蓋範圍最多只記到昨天，所以盤中先跑過、收盤後再跑也不會漏掉當天資料。
- **已確認的 Yahoo 代號**：上櫃股第一次會自動嘗試 `.TW` → `.TWO`，成功後記住，之後直接使用不再重試。

若懷疑資料有問題（例如除權息後還原股價變動），用 `--full` 整段重建。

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

## 技術指標與 K 線型態

下載好日線資料後，用 `features.py` 透過 **TA-Lib** 算出技術指標與 K 線型態，
輸出成 `*_features.csv` 給 AI 特徵工程使用。

```bash
# 先下載，再產生特徵（讀 data/2330_yfinance.csv → data/2330_yfinance_features.csv）
python download.py 2330 --start 2021-01-01
python features.py 2330 --start 2021-01-01

# 只算技術指標、不含 K 線型態
python features.py 2330 --no-patterns

# 直接指定輸入 CSV，並印出最近出現的 K 線型態
python features.py --csv data/2330_yfinance.csv --show-patterns
```

- **技術指標**：均線 `ma/ema`、`rsi`、KD（`kd_k`/`kd_d`）、MACD、布林通道、`atr`、量能均線。
  週期全部可透過 `FeatureConfig` 自訂。
- **K 線型態**：TA-Lib 全部 61 種型態（`cdl_` 開頭欄位），值為 `+100`（看漲）/ `-100`（看跌）/ `0`（未出現）；可指定只算其中幾種。

參數可自訂，也可在 Python 中直接使用：

```python
from stock_data import indicators, storage

df = storage.load("data/2330_yfinance.csv")

# 自訂參數：MA 只算 5/50、KD 週期 20、只納入三白兵與三烏鴉
cfg = indicators.FeatureConfig(
    ma_periods=(5, 50), kd=(20, 3, 3),
    patterns=("CDL3WHITESOLDIERS", "CDL3BLACKCROWS"),
)
feat = indicators.build_features(df, cfg)         # patterns=None → 全部 61 種
signals = indicators.describe_patterns(feat)      # 整理成「哪天出現哪些型態」（中文）
```

> **安裝提醒**：TA-Lib 需要底層 C 函式庫。近期 PyPI 已提供內含 C 函式庫的預編譯
> wheel，多數環境 `pip install TA-Lib` 即可；若失敗請參考
> [ta-lib-python](https://github.com/TA-Lib/ta-lib-python) 安裝 C 函式庫。

## 網頁版：AI 特徵資料集產生器（Streamlit）

用瀏覽器**設定技術參數、挑選 K 線型態、產生給 AI 用的特徵資料集並檢視資料**。
專注在資料集本身，不畫線圖。

```bash
pip install -r requirements.txt
streamlit run app.py
# 瀏覽器自動開啟 http://localhost:8501
```

Win10 也是同樣兩行指令即可啟動。介面提供：

- **資料**：輸入股票代號 / 選資料來源 / 起訖日期，一鍵下載或增量更新（`--full` 可整段重抓）。
- **技術指標參數**：自由設定 MA 均線週期（5~240）、KD 週期（4~60）與平滑、RSI 週期、
  MACD、布林通道、ATR 等。
- **K 線型態挑選**：用中文勾選要納入資料集的型態（三白兵、三烏鴉、晨星、夜星、吞噬…），可一鍵全選 61 種。
- **檢視資料**：即時看特徵資料表、各型態出現次數統計，並下載完整 `*_features.csv`。

> 網頁層與後續 AI 模型（TensorFlow/Keras、PyTorch、RL、LLM 皆可）互相獨立——
> 模型只需讀取 `*_features.csv`，不影響此介面。

## 專案結構

```
stock_data/
├── symbols.py          # 台股代號處理（.TW / .TWO）
├── storage.py          # CSV 快取與增量更新（.meta.json 涵蓋範圍）
├── updater.py          # 下載／增量更新共用邏輯（CLI 與網頁共用）
├── yfinance_source.py  # Yahoo Finance 來源
├── twse_source.py      # 證交所官方 API 來源
├── finmind_source.py   # FinMind 來源
└── indicators.py       # 技術指標與 K 線型態（TA-Lib，參數可設定）
download.py             # CLI 入口（下載，增量更新）
features.py             # CLI 入口（技術指標 / K 線型態資料集）
app.py                  # 網頁版入口：AI 特徵資料集產生器（streamlit run app.py）
```

## 下一步規劃

1. ~~增量更新（只補下載缺少的日期）與本地快取~~ ✅ 已完成
2. ~~技術指標計算（MA、KD、RSI、MACD、布林通道）+ K 線型態辨識~~ ✅ 已完成
3. ~~網頁版：AI 特徵資料集產生器（Streamlit，參數設定 + 型態挑選 + 資料檢視）~~ ✅ 已完成
4. AI 模型訓練資料集產生（特徵工程 + 標籤）與模型（LSTM / RL / LLM）
