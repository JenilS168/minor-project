
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split  
from sklearn.linear_model import LinearRegression      
from sklearn.metrics import mean_squared_error, r2_score

#User settings
STOCK_SYMBOL = "TCS.NS"      
START_DATE = "2015-01-01"
END_DATE = "2025-01-01"
TEST_SIZE = 0.2              

# Load data from Yahoo Finance
print(f"Downloading data for {STOCK_SYMBOL} ...")
data = yf.download(STOCK_SYMBOL, start=START_DATE, end=END_DATE)  


data = data[["Open", "High", "Low", "Close", "Volume"]]

data.dropna(inplace=True)

print("Data head:")
print(data.head())

#  Feature engineering

data["Return"] = data["Close"] - data["Open"]
data["5_day_MA"] = data["Close"].rolling(window=5).mean()
data["10_day_MA"] = data["Close"].rolling(window=10).mean()


data.dropna(inplace=True)

#  Create label: next-day Close price
data["Next_Close"] = data["Close"].shift(-1)
data.dropna(inplace=True)

# Prepare features (X) and target (y)
feature_cols = ["Open", "High", "Low", "Close", "Volume", "Return", "5_day_MA", "10_day_MA"]
X = data[feature_cols].values
y = data["Next_Close"].values

print("Feature shape:", X.shape)
print("Target shape:", y.shape)

# Train-test split (time-order preserved by not shuffling) 
split_index = int(len(X) * (1 - TEST_SIZE))
X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

print("Train size:", X_train.shape[0], "Test size:", X_test.shape[0])

# Train Linear Regression model 
model = LinearRegression()
model.fit(X_train, y_train)

#  Make predictions
y_pred = model.predict(X_test)

#  Evaluation metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("Root Mean Squared Error (RMSE):", rmse)
print("R-squared:", r2)

# Plot actual vs predicted Close price for test period
test_dates = data.index[split_index:] 

plt.figure(figsize=(12, 6))
plt.plot(test_dates, y_test, label="Actual Close", color="blue")
plt.plot(test_dates, y_pred, label="Predicted Next-Day Close", color="red")
plt.xlabel("Date")
plt.ylabel("Price")
plt.title(f"{STOCK_SYMBOL} - Actual vs Predicted Next-Day Close (Linear Regression)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Example: Predict the next day after the last row
last_row = data.iloc[-1]
last_features = last_row[feature_cols].values.reshape(1, -1)
next_day_pred = model.predict(last_features)[0]
print(f"Last available date in dataset: {data.index[-1].date()}")
print(f"Actual Close on last date: {last_row['Close']}")
print(f"Predicted Close for next day: {next_day_pred}")
