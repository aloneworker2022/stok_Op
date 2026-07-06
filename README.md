# stok_Op — 台股 AI 分析專案

股票分析 / AI 學習專案，最終目標：**訓練一個強化學習（RL）agent 學會台股操作**。

分層由下往上：**資料下載** → **特徵工程** → **RL 交易環境** → **RL agent（下一步）**。
目前已完成前三層，並用「傻策略」驗證整條管線含交易成本後可信可跑。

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

## 強化學習交易（RL）

目標是讓 agent 自己學會「何時進場、何時空手」。單股・只做多起步。

```python
from features import dataset
from features.dataset import FEATURE_COLUMNS
from envs.trading_env import SingleStockTradingEnv, buy_and_hold_net_worth
from stock_data import yfinance_source

# 1) 資料 → 特徵（定態化、含技術指標、防前視偏誤）
df = yfinance_source.download("2330", start="2015-01-01")
feat = dataset.build_features(df)

# 2) 依日期切分（絕不隨機切），標準化只用訓練段統計量（防資料洩漏）
split = dataset.split_by_date(feat, train_end="2022-12-31", val_end="2023-12-31")
scaler = dataset.Standardizer().fit(split.train)
train = scaler.transform(split.train)

# 3) 建立交易環境（Gymnasium 介面，內含台股交易成本）
env = SingleStockTradingEnv(train, FEATURE_COLUMNS)
# 之後就能接 stable-baselines3 的 PPO：model = PPO("MlpPolicy", env).learn(...)
```

先跑端到端示範（免連網，用合成資料驗證管線）：

```bash
python examples/rl_demo.py        # 傻策略 vs buy&hold
python examples/rl_demo.py 2330   # 換成真實台股
```

### 訓練 PPO agent

用 stable-baselines3 的 PPO 學習進出場，並做 walk-forward 評估（訓練／驗證／
測試三段各自完整回測、與 buy&hold 對照）：

```bash
pip install -r requirements-dev.txt          # 會裝 stable-baselines3 + torch

python -m agents.train                        # 合成資料，快速煙霧測試
python -m agents.train 2330 --timesteps 200000
python -m agents.train 2330 --train-end 2022-12-31 --val-end 2023-12-31 --save ppo_2330
```

訓練環境用**隨機起點 + 固定 episode 長度**增加樣本多樣性；評估時關掉、完整走一遍。
輸出每段的最終淨值、年化報酬、夏普值、最大回撤、換手次數，以及對 buy&hold 的超額。

> ⚠️ **看樣本外、多跑幾個 seed 才算數。** RL 做股票極容易在訓練段亮眼、樣本外崩。
> 合成的隨機漫步資料本來就沒有可學的訊號，agent 打不贏 buy&hold 是正常且正確的
> ——這也反過來證明管線沒有前視偏誤／資料洩漏（否則測試段會出現假的好績效）。

### RL 設計重點（為什麼這樣切）

- **只做多、部位 {0,1}**：動作空間最單純，先確認「有沒有訊號」再加複雜度。
- **交易成本進獎勵**：買 0.1425%、賣 0.1425% + 證交稅 0.3%。不模擬成本的策略是幻覺。
- **定態特徵**：餵報酬率／比值／0~1 指標，不餵原始股價（非定態學不動、易過擬合）。
- **防前視 & 防洩漏**：指標只用過去資料；標準化統計量只取訓練段；切分依時間、非隨機。
- **獎勵 = log(1 + 當日投組淨報酬)**：複利下較穩定。
- **buy&hold 基準**：任何策略打不贏就沒意義，環境內建對照。

## 專案結構

```
stock_data/             # 資料來源（增量更新 CSV 快取）
├── symbols.py          #   台股代號處理（.TW / .TWO）
├── storage.py          #   CSV 快取與增量更新（.meta.json 涵蓋範圍）
├── yfinance_source.py  #   Yahoo Finance 來源
├── twse_source.py      #   證交所官方 API 來源
└── finmind_source.py   #   FinMind 來源
features/               # 特徵工程
├── indicators.py       #   技術指標（MA/RSI/MACD/KD/布林，全部因果）
└── dataset.py          #   RL 特徵矩陣、日期切分、防洩漏標準化
envs/                   # 強化學習環境
└── trading_env.py      #   單股・只做多、含交易成本的 Gymnasium 環境
agents/                 # 強化學習 agent
├── metrics.py          #   績效指標（總報酬/年化/夏普/最大回撤/換手）
├── backtest.py         #   在環境上回測 policy 或 PPO model，對照 buy&hold
└── train.py            #   PPO 訓練 + walk-forward 評估 CLI
examples/rl_demo.py     # 端到端示範（傻策略 vs buy&hold）
tests/                  # pytest（指標因果性、防洩漏、環境成本、績效指標）
download.py             # 資料下載 CLI 入口
```

## 測試

```bash
pip install -r requirements-dev.txt
pytest
```

## 下一步規劃

1. ~~增量更新（只補下載缺少的日期）與本地快取~~ ✅ 已完成
2. ~~技術指標計算（MA、KD、RSI、MACD、布林通道）~~ ✅ 已完成
3. ~~RL 特徵矩陣與交易環境（含交易成本、防前視／洩漏）~~ ✅ 已完成
4. ~~接 PPO agent 訓練（stable-baselines3）+ walk-forward 回測與績效指標~~ ✅ 已完成
5. 調參與驗證：多 seed 穩健性、超參數搜尋，確認在真實台股上樣本外是否有穩定 edge
6. 加入 FinMind 籌碼特徵（三大法人、融資融券）強化狀態表徵
7. 進階：可多可空、投資組合配置
