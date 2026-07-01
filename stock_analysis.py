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
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Use Apple stock for prediction
df = yf.download("AAPL", start="2020-01-01", end="2025-01-01")

# Keep only Close price
df = df[['Close']].dropna()

# Create target (next day price)
df['Target'] = df['Close'].shift(-1)
df = df[:-1]

X = df[['Close']]
y = df['Target']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Plot results
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Actual Price")
plt.plot(predictions, label="Predicted Price")
plt.title("Stock Price Prediction (Simple ML Model)")
plt.legend()
plt.show()