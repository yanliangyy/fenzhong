import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import akshare as ak
from ta.momentum import RSIIndicator
from ta.trend import MACD

import datetime
END = datetime.date.today().strftime("%Y%m%d")
START = (datetime.date.today() - datetime.timedelta(days=365*10)).strftime("%Y%m%d")

plt.rcParams['figure.figsize'] = (12, 8)

# --- 参数 ---
TICKER = "002027"       # 分众传媒，不带 .SZ
# START = "20241017"      # 起始日期（格式：YYYYMMDD）
# END = "20251017"        # 结束日期
OUT_CSV = "002027_daily.csv"

# --- 下载数据 ---
print(f"Downloading {TICKER} historical data from {START} to {END} ...")

data = ak.stock_zh_a_hist(
    symbol=TICKER,
    period="daily",
    start_date=START,
    end_date=END,
    adjust="qfq"
)

if data is None or data.empty:
    raise SystemExit("下载失败：请检查 akshare 或代码。")

data.rename(columns={
    "日期": "Date",
    "开盘": "Open",
    "收盘": "Close",
    "最高": "High",
    "最低": "Low",
    "成交量": "Volume",
}, inplace=True)

data["Date"] = pd.to_datetime(data["Date"])
data.set_index("Date", inplace=True)
data.to_csv(OUT_CSV)
print("✅ 数据保存成功:", OUT_CSV)

# --- 计算指标 ---
df = data.copy()
df["MA5"] = df["Close"].rolling(5).mean()
df["MA10"] = df["Close"].rolling(10).mean()
df["MA20"] = df["Close"].rolling(20).mean()

rsi = RSIIndicator(df["Close"], window=14)
df["RSI"] = rsi.rsi()

macd = MACD(df["Close"], window_slow=26, window_fast=12, window_sign=9)
df["MACD"] = macd.macd()
df["MACD_signal"] = macd.macd_signal()
df["MACD_hist"] = macd.macd_diff()

# --- 绘图 ---
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, figsize=(14, 10),
                                    gridspec_kw={'height_ratios': [3, 1, 1]})

# 价格+均线
ax1.plot(df.index, df["Close"], label="Close", linewidth=1.2)
ax1.plot(df.index, df["MA5"], label="MA5")
ax1.plot(df.index, df["MA10"], label="MA10")
ax1.plot(df.index, df["MA20"], label="MA20")
ax1.set_title("分众传媒 技术分析图")
ax1.legend()
ax1.grid(True)

# MACD
ax2.bar(df.index, df["MACD_hist"], label="MACD_hist")
ax2.plot(df.index, df["MACD"], label="MACD")
ax2.plot(df.index, df["MACD_signal"], label="Signal")
ax2.legend()
ax2.set_ylabel("MACD")

# RSI
ax3.plot(df.index, df["RSI"], label="RSI(14)")
ax3.axhline(70, color="r", linestyle="--", linewidth=0.6)
ax3.axhline(30, color="g", linestyle="--", linewidth=0.6)
ax3.legend()
ax3.set_ylabel("RSI")

plt.tight_layout()
plt.savefig("002027_technical.png", dpi=150)
print("✅ 图表保存成功: 002027_technical.png")
