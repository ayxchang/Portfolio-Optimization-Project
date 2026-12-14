import pandas as pd
import numpy as np
import yfinance as yf

from pathlib import Path

tickers = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "JPM", "ISRG", "LMT", "CVS", "CNP"]
start_date = "2021-01-01"
end_date = "2026-01-01"

stocks_df = yf.download(tickers,start=start_date,end=end_date,interval="1d",auto_adjust=True,)
closing_prices = stocks_df["Close"]
closing_prices = closing_prices.dropna()

csv_path = Path("Data Files") / "stock_data.csv"
closing_prices.to_csv(csv_path)

print("Header:\n", stocks_df.head())
print("Tail:\n", stocks_df.head())
print("Dimensions:\n", stocks_df.shape)
print("Date Range:", start_date, " to ", end_date)