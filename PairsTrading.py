import yfinance as yf
import statsmodels.tsa.stattools as stattools
import statsmodels.api as sm
import matplotlib.pyplot as plt
import pandas as pd

ticker1 = "MCD"
ticker2 = "YUM"
start = "2018-01-01"
end = "2025-12-31"

data = yf.download([ticker1,ticker2],start=start, end=end)
prices = data["Close"].dropna()

X = sm.add_constant(prices[ticker2])
y = prices[ticker1]

model = sm.OLS(y,X).fit()
alpha = model.params["const"]
hedge_ratio = model.params[ticker2]

spread = y - alpha - hedge_ratio*prices[ticker2]

adf_result = stattools.adfuller(spread, regression="c", autolag="AIC")

print(f"p-value: {adf_result[1]}")
#if p-value<0.05, then the two stocks are cointegrated

plt.plot(spread)
plt.title("Movement of Spread")
plt.axhline(spread.mean(), color="red", linestyle="--")
plt.savefig("Spread.png", dpi=300)
plt.close()

rolling_mean = spread.rolling(window=60).mean()
rolling_std = spread.rolling(window=60).std()
zscore = (spread - rolling_mean) / rolling_std

strategy = prices.copy()

strategy["zscore"] = zscore
strategy = strategy.dropna()
strategy["position"] = pd.NA
strategy.loc[strategy["zscore"]>2, "position"] = -1
strategy.loc[strategy["zscore"]<-2, "position"] = 1
strategy.loc[strategy["zscore"].abs()<0.15, "position"] = 0

strategy["position"] = strategy["position"].ffill().fillna(0)

returns = prices.pct_change().dropna()
strategy["spread_ret"] = returns[ticker1] - hedge_ratio * returns[ticker2]
strategy["strategy_ret"] = strategy["position"].shift(1) * strategy["spread_ret"]
strategy["cum_pnl"] = strategy["strategy_ret"].cumsum()


initial_capital = 100000

strategy["equity_curve"] = (1 + strategy["strategy_ret"]).cumprod() * initial_capital
strategy["pnl"] = strategy["equity_curve"] - initial_capital
total_return = strategy["equity_curve"].iloc[-1] / initial_capital - 1
n_years = (strategy.index[-1] - strategy.index[0]).days / 365
cagr = (strategy["equity_curve"].iloc[-1] / initial_capital) ** (1/n_years) - 1
vol = strategy["strategy_ret"].std() * (252 ** 0.5)
sharpe = strategy["strategy_ret"].mean() / strategy["strategy_ret"].std() * (252 ** 0.5)

print(total_return, n_years, cagr, vol, sharpe)

plt.figure(figsize=(12,6))
strategy["equity_curve"].plot(label="Mean Reversion Returns on $100,000 invested")
plt.legend()
plt.show()

# Comparison of Mean reversion strategy against Classic Buy and Hold
buy_hold_equity = (1 + returns[ticker1]).cumprod() * initial_capital

plt.figure(figsize=(12,6))
strategy["equity_curve"].plot(label="Mean Reversion Strategy")
buy_hold_equity.plot(label="Buy & Hold MCD")
plt.title("Strategy vs Buy & Hold")
plt.ylabel("Portfolio Value ($)")
plt.legend()
plt.savefig("Comparative strategy.png", dpi=300)
plt.close()
