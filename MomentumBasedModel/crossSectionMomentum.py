import pandas as pd
import numpy as np
import yfinance as yf

tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "JNJ", "JPM", "V", "PG"]

data = yf.download(tickers, start="2016-01-01", end="2026-01-01")['Close']
monthly_prices = data.resample('M').last()
monthly_returns = monthly_prices.pct_change()

# 12-1 Momemtum strategy
lookback = 12
skip = 1

momentum_signal = monthly_prices.shift(skip)/monthly_prices.shift(lookback)-1

def get_portfolio(momentum, quantile=0.1):
    mom = momentum.dropna()
    if mom.empty:
        return [], []

    ranks = mom.rank(ascending=False)
    n = len(ranks)
    top_n = int(n * quantile)
    bottom_n = int(n * quantile)
    
    longs = ranks[ranks <= top_n].index
    shorts = ranks[ranks >= n - bottom_n + 1].index
    return longs, shorts

portfolio_returns = []

for date in monthly_returns.index[lookback+skip:]:
    longs, shorts = get_portfolio(momentum_signal.loc[date])
    
    if not longs.empty and not shorts.empty:
        r_long = monthly_returns.loc[date, longs].mean()
        r_short = monthly_returns.loc[date, shorts].mean()
        portfolio_returns.append(r_long - r_short)
    else:
        portfolio_returns.append(0)

momentum_strategy = pd.Series(portfolio_returns,index=monthly_returns.index[lookback+skip:])

cumulative = (1 + momentum_strategy).cumprod()

print("CAGR:", (cumulative.iloc[-1]**(12/len(cumulative)) - 1))
print("Sharpe Ratio:", momentum_strategy.mean()/momentum_strategy.std() * np.sqrt(12))

import matplotlib.pyplot as plt
plt.plot(cumulative)
plt.title("Cross-Sectional Momentum Strategy (Long top 10%, Short bottom 10%)")
plt.savefig("CrossSectMomentum.png",dpi=300)
plt.close()
