# backtest_fenzhong.py
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
import os
import akshare as ak

import datetime
END = datetime.date.today().strftime("%Y%m%d")
START = (datetime.date.today() - datetime.timedelta(days=365*10)).strftime("%Y%m%d")

# ------------ 参数区（按需修改） ------------
TICKER = "002027.SZ"            # 分众传媒
# START = "20140101"
# END = datetime.date.today().isoformat()
INITIAL_CAPITAL = 100000.0      # 初始资金（单位：元）
COMMISSION = 0.0003             # 单边手续费（0.03%）
SLIPPAGE = 0.0                  # 滑点（按比例），例如0.001代表0.1%
USE_TALIB = False               # 如果安装了 talib-binary 并想用它，可设 True
# --------------------------------------------

def download_data(ticker, start, end):
    # A股代码需要加市场后缀，比如分众传媒是 002027
    # stock_df = ak.stock_zh_a_hist(symbol="002027", period="daily", start_date="20180101", end_date="20251016", adjust="qfq")
    # stock_df.rename(columns={"日期":"Date","开盘":"Open","收盘":"Close","最高":"High","最低":"Low","成交量":"Volume"}, inplace=True)
    # stock_df["Date"] = pd.to_datetime(stock_df["Date"])
    # stock_df.set_index("Date", inplace=True)
    # return stock_df

    # 将日期格式从 YYYY-MM-DD 转成 YYYYMMDD
    start_fmt = start.replace("-", "")
    end_fmt = end.replace("-", "")
    stock_df = ak.stock_zh_a_hist(
        symbol=ticker.replace(".SZ", "").replace(".SH", ""),
        period="daily",
        start_date=start,
        end_date=end,
        adjust="qfq"
    )
    stock_df.rename(columns={"日期":"Date","开盘":"Open","收盘":"Close","最高":"High","最低":"Low","成交量":"Volume"}, inplace=True)
    stock_df["Date"] = pd.to_datetime(stock_df["Date"])
    stock_df.set_index("Date", inplace=True)
    return stock_df

# MACD 用 pandas 实现（不依赖 talib）
def macd_pandas(close, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - signal_line
    return macd, signal_line, hist

def prepare_indicators(df):
    df = df.copy()
    df['MA5'] = df['Close'].rolling(window=5, min_periods=1).mean()
    df['MA20'] = df['Close'].rolling(window=20, min_periods=1).mean()
    df['EMA12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA26'] = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'], df['MACD_SIGNAL'], df['MACD_HIST'] = macd_pandas(df['Close'])
    return df

def generate_signals(df):
    df = df.copy()
    df['MA5_prev'] = df['MA5'].shift(1)
    df['MA20_prev'] = df['MA20'].shift(1)
    # 买入信号：MA5 上穿 MA20 且 MACD_hist > 0
    df['signal_buy'] = ((df['MA5_prev'] <= df['MA20_prev']) & (df['MA5'] > df['MA20']) & (df['MACD_HIST'] > 0)).astype(int)
    # 卖出信号：MA5 下穿 MA20 或 MACD_hist < 0
    df['signal_sell'] = (((df['MA5_prev'] >= df['MA20_prev']) & (df['MA5'] < df['MA20'])) | (df['MACD_HIST'] < 0)).astype(int)
    return df

def run_backtest(df):
    cash = INITIAL_CAPITAL
    position = 0.0   # 持仓数量（股）
    equity = INITIAL_CAPITAL
    equity_curve = []
    trades = []      # 记录逐笔交易
    in_position = False
    entry_price = None
    entry_idx = None

    for i in range(len(df)-1):  # 用到 next day prices for execution
        today = df.index[i]
        next_day = df.index[i+1]
        row = df.iloc[i]
        row_next = df.iloc[i+1]

        # 买入信号：在 next_day 的开盘价以全部仓位买入
        if row['signal_buy'] == 1 and (not in_position):
            exec_price = row_next['Open'] * (1 + SLIPPAGE)
            # 计算手续费和股数
            buy_amount = cash  # 全仓
            shares = (buy_amount * (1 - COMMISSION)) / exec_price
            shares = np.floor(shares)  # 取整股，或者保留小数也可
            cost = shares * exec_price * (1 + COMMISSION)  # 买入总耗费（含手续费）
            if shares > 0 and cost <= cash * 1.0001:
                position = shares
                cash -= cost
                in_position = True
                entry_price = exec_price
                entry_idx = next_day
                trades.append({
                    'entry_date': next_day,
                    'entry_price': exec_price,
                    'shares': shares,
                    'cost': cost,
                    'exit_date': None,
                    'exit_price': None,
                    'pnl': None
                })
                #print(f"BUY {next_day.date()} @ {exec_price:.3f} shares={shares}")
        # 卖出信号：如果持仓且出现卖出信号，则在 next_day 开盘价平仓
        if row['signal_sell'] == 1 and in_position:
            exec_price = row_next['Open'] * (1 - SLIPPAGE)
            proceeds = position * exec_price * (1 - COMMISSION)
            cash += proceeds
            pnl = proceeds - trades[-1]['cost']
            trades[-1].update({
                'exit_date': next_day,
                'exit_price': exec_price,
                'pnl': pnl
            })
            # 清仓
            position = 0.0
            in_position = False
            entry_price = None
            entry_idx = None
            #print(f"SELL {next_day.date()} @ {exec_price:.3f} pnl={pnl:.2f}")

        # 计算当日权益（按当日收盘估值）
        market_value = position * row['Close']
        equity = cash + market_value
        equity_curve.append({'date': today, 'equity': equity})

    # 回测末尾若仍持仓，按最后一日收盘价平仓
    if in_position and position > 0:
        last_idx = df.index[-1]
        last_close = df.iloc[-1]['Close']
        exec_price = last_close * (1 - SLIPPAGE)
        proceeds = position * exec_price * (1 - COMMISSION)
        cash += proceeds
        pnl = proceeds - trades[-1]['cost']
        trades[-1].update({
            'exit_date': last_idx,
            'exit_price': exec_price,
            'pnl': pnl
        })
        position = 0.0
        in_position = False

    # 构造 equity DataFrame
    equity_df = pd.DataFrame(equity_curve).set_index('date')
    # 补最后一天权益值
    final_equity = cash
    equity_df.loc[df.index[-1]] = final_equity

    trades_df = pd.DataFrame(trades)
    return equity_df.sort_index(), trades_df

def analyze_performance(equity_df, trades_df):
    results = {}
    equity = equity_df['equity']
    returns = equity.pct_change().fillna(0)
    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    days = (equity.index[-1] - equity.index[0]).days
    annual_factor = 252.0
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (annual_factor / days) - 1 if days>0 else 0
    ann_vol = returns.std() * np.sqrt(annual_factor)
    sharpe = (cagr) / ann_vol if ann_vol > 0 else np.nan

    # max drawdown
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    max_dd = drawdown.min()
    max_dd_end = drawdown.idxmin()
    # find start of that drawdown
    roll_max_before = equity[:max_dd_end].cummax()
    max_dd_start = roll_max_before[roll_max_before==roll_max_before.max()].index[-1] if not roll_max_before.empty else equity.index[0]

    # trades stats
    trades = trades_df.copy()
    trades['pnl'] = trades['pnl'].astype(float)
    wins = trades[trades['pnl'] > 0]
    loss = trades[trades['pnl'] <= 0]
    win_rate = len(wins) / len(trades) if len(trades) > 0 else np.nan
    avg_win = wins['pnl'].mean() if len(wins)>0 else 0
    avg_loss = loss['pnl'].mean() if len(loss)>0 else 0
    total_trades = len(trades)

    results.update({
        'initial_capital': INITIAL_CAPITAL,
        'final_capital': float(equity.iloc[-1]),
        'total_return': total_return,
        'cagr': cagr,
        'annual_vol': ann_vol,
        'sharpe': sharpe,
        'max_drawdown': float(max_dd),
        'max_dd_start': str(max_dd_start),
        'max_dd_end': str(max_dd_end),
        'total_trades': total_trades,
        'win_rate': float(win_rate) if not np.isnan(win_rate) else win_rate,
        'avg_win': float(avg_win),
        'avg_loss': float(avg_loss)
    })
    return results

def main():
    df = download_data(TICKER, START, END)
    df = prepare_indicators(df)
    df = generate_signals(df)
    equity_df, trades_df = run_backtest(df)
    perf = analyze_performance(equity_df, trades_df)

    print("=== 回测结果 ===")
    for k,v in perf.items():
        print(f"{k}: {v}")
    print("\n交易次数:", perf['total_trades'])
    print("胜率:", perf['win_rate'])

    # 保存交易明细
    if not trades_df.empty:
        trades_df.to_csv("trade_log.csv", index=False)
        print("交易明细已保存 -> trade_log.csv")
    # 画权益曲线
    plt.figure(figsize=(10,6))
    equity_df['equity'].plot()
    plt.title(f"Equity Curve: {TICKER}")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("equity_curve.png")
    print("权益曲线已保存 -> equity_curve.png")
    plt.close()

if __name__ == "__main__":
    main()
