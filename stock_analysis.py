import yfinance as yf
import matplotlib.pyplot as plt

# 📊 STEP 1: Download data for multiple stocks
stocks = ["AAPL", "TSLA", "GOOGL"]

data = {}

for stock in stocks:
    data[stock] = yf.download(stock, start="2020-01-01", end="2025-01-01")

# 📈 STEP 2: Plot Closing Prices
plt.figure(figsize=(12,6))

for stock in stocks:
    plt.plot(data[stock]['Close'], label=stock)

plt.title("Stock Price Comparison (AAPL vs TSLA vs GOOGL)")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()