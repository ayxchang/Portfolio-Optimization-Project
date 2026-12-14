Portfolio Optimization Using Python

Project Overview:
+ Apply Modern Portfolio Theory to construct and evaluate investment portfolios using historical stock market data. Using Python, I analyzed the risk-return characteristics of 10 publicly traded stocks and implemented portfolio optimization techniques to identify allocations that minimize volatility and maximize risk-adjusted returns.

Data:
+ Source Data: Yahoo Finance (via yfinance)
+ Period Range: January 01, 2021 – January 01, 2026
+ Stock Tickers: AAPL, MSFT, NVDA, GOOGL, AMZN, JPM, ISRG, LMT, CVS, CNP
+ Frequency: Daily adjusted closing prices

Methodology:
+ Calculated daily stock returns and annualized expected returns and volatility.
+ Calculated annualized covariance matrix to evaluate portfolio-level risk.
+ Simulated 50,000 randomly weighted portfolios.
+ Evaluated portfolio performance using Sharpe ratio, assuming a 3.31% risk-free rate (average 3month US Tresaury bill rate over period range).
+ Applied constrained optimization using SciPy's SLSQP algorithm to identify minimum-volatility and maximum-Sharpe portfolios.
+ Constructed the efficient frontier by minimizing portfolio volatility across a range of target returns, subject to fully invested and long-only constraints.

Portfolio Strategies:
+ Equal-Weight Portfolio: Allocated 10% to each stock.
+ Minimum-Volatility Portfolio: Identified the allocation with the lowest possible portfolio volatility.
+ Maximum-Sharpe Portfolio: Identified the allocation that maximizes risk-adjusted returns.
+ Efficient Frontier: Evaluated the optimal risk-return tradeoff across 100 different target returns.

Libraries:
+ NumPy
+ pandas
+ SciPy
+ Matplotlib
+ yfinance

Limitations:
+ Expected returns and covariance estimates are based on historical data and may not represent future performance.
+ Assumes a constant 3.31% risk-free rate.
+ Assumes longing only (no shorting of stocks).
+ Excludes transaction costs, taxes, and liquidity constraints.
+ Assumes annualization using 252 trading days per year (arithmetic average of daily returns * 252).