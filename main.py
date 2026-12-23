import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Download TCS stock data
data = yf.download("TCS.NS", period="2y",
                   auto_adjust=True, progress=False)

close = data["Close"]

if isinstance(close, pd.DataFrame):
    close = close.iloc[:, 0]

df = pd.DataFrame({"Close": close}).dropna()

# Create previous price features
for i in range(1, 6):
    df[f"lag_{i}"] = df["Close"].shift(i)

df = df.dropna()

X = df[[f"lag_{i}" for i in range(1, 6)]]
y = df["Close"]

# Split training and testing data
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

# Train the model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predict prices
predictions = model.predict(X_test)

error = mean_absolute_error(y_test, predictions)

print("TCS Stock Price Forecasting")
print("Mean Absolute Error:", round(error, 2))

# Display graph
plt.figure(figsize=(10, 5))
plt.plot(y_test.index, y_test.values, label="Actual Price")
plt.plot(y_test.index, predictions, label="Predicted Price")
plt.title("TCS Stock Price Forecasting")
plt.xlabel("Date")
plt.ylabel("Price (INR)")
plt.legend()
plt.tight_layout()
plt.savefig("stock_prediction.png")
plt.show()