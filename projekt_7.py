#========================
#       Exercise 1 (c)
#========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
import matplotlib.dates as mdates
from matplotlib.ticker import NullLocator

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


df = pd.read_csv("261972_training.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values("timestamp").copy()

df["lag1"] = df["Demand"].shift(1)
df["hour"] = df["timestamp"].dt.hour

features = ["lag1", "hour"]
target = "Demand"

df = df.dropna(subset=features + [target]).copy()


# Define chronological split dates
train_end = pd.Timestamp("2014-03-03", tz="UTC")
val_end = pd.Timestamp("2014-05-05", tz="UTC")
test_end = pd.Timestamp("2014-07-01", tz="UTC")

train = df[df["timestamp"] < train_end].copy()

validation = df[
    (df["timestamp"] >= train_end) &
    (df["timestamp"] < val_end)
].copy()

test = df[
    (df["timestamp"] >= val_end) &
    (df["timestamp"] < test_end)
].copy()

print("TRAINING PERIOD")
print(train["timestamp"].min(), "to", train["timestamp"].max())

print("\nVALIDATION PERIOD")
print(validation["timestamp"].min(), "to", validation["timestamp"].max())

print("\nTEST PERIOD")
print(test["timestamp"].min(), "to", test["timestamp"].max())


# Evaluation metrics (RMSE)

normalization_std = train[target].std()

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    nrmse = (rmse / normalization_std) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "NRMSE (%)": nrmse
    }


# 5. Walk-forward validation
# Use the last 7 days of the validation period.
# One fold = one day.

fold_dates = pd.date_range(
    start="2014-04-28",
    end="2014-05-04",
    freq="D",
    tz="UTC"
)

fold_results = []

for day in fold_dates:

    next_day = day + pd.Timedelta(days=1)

    # Expanding training window:
    # All observations before the current day
    fold_train = df[df["timestamp"] < day]

    # Predict only the current day
    fold_val = df[
        (df["timestamp"] >= day) &
        (df["timestamp"] < next_day)
    ]

    X_train = fold_train[features]
    y_train = fold_train[target]

    X_val = fold_val[features]
    y_val = fold_val[target]

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_val)

    # Calculate metrics
    scores = calculate_metrics(y_val, predictions)

    fold_results.append({
        "Date": day.date(),
        **scores
    })


# Displaying daily validation results
fold_results = pd.DataFrame(fold_results)

print("\nWALK-FORWARD VALIDATION RESULTS")
print(fold_results.round(4).to_string())

print("\nAVERAGE VALIDATION METRICS")
display(
    fold_results[["MAE", "RMSE", "NRMSE (%)"]]
    .mean()
    .to_frame("Average")
    .round(4)
)

final_train = pd.concat([train, validation])

X_final_train = final_train[features]
y_final_train = final_train[target]

X_test = test[features]
y_test = test[target]

final_model = LinearRegression()

final_model.fit(X_final_train, y_final_train)

test_predictions = final_model.predict(X_test)

test_scores = calculate_metrics(
    y_test,
    test_predictions
)

print("\nFINAL TEST RESULTS")
display(
    pd.DataFrame([test_scores]).round(4)
)


# daily validation performance

fold_results.plot(
    x="Date",
    y="MAE",
    kind="line",
    marker="o",
    figsize=(9, 4),
    title="Daily Walk-Forward Validation - MAE"
)

plt.ylabel("MAE")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


# actual vs predicted test demand

plt.figure(figsize=(12, 5))

plt.plot(
    test["timestamp"],
    y_test,
    label="Actual demand"
)

plt.plot(
    test["timestamp"],
    test_predictions,
    label="Predicted demand"
)

plt.title("Actual vs Predicted Electricity Demand")
plt.xlabel("Date")
plt.ylabel("Demand")
plt.legend()
plt.tight_layout()
plt.show()

#========================
#       Exercise 3 
#========================

df["lag_24"] = df["Demand"].shift(24)

df["moving_average_24h"] = (
    df["Demand"].shift(1).rolling(24).mean()
)

valid = df.dropna(
    subset=["Demand", "lag1", "lag_24", "moving_average_24h"]
).copy()

valid = valid.set_index("timestamp").sort_index()

# Chronological split
train_end = pd.Timestamp("2014-03-03", tz="UTC")
validation_end = pd.Timestamp("2014-05-05", tz="UTC")

train = valid.loc[valid.index < train_end].copy()

validation = valid.loc[
    (valid.index >= train_end) &
    (valid.index < validation_end)
].copy()

test = valid.loc[valid.index >= validation_end].copy()

# Fixed NRMSE denominator from initial training data
train_std = train["Demand"].std()

def calculate_metrics(actual, predicted):
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    nrmse = (rmse / train_std) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "NRMSE (%)": nrmse,
        "Observations": len(actual)
    }

# Three baseline models
baselines = {
    "Naive (lag-1)": "lag1",
    "Seasonal naive (lag-24)": "lag_24",
    "Moving average (24h)": "moving_average_24h"
}

# Validation evaluation
validation_results = []

for name, column in baselines.items():
    metrics = calculate_metrics(
        validation["Demand"],
        validation[column]
    )

    validation_results.append({
        "Baseline": name,
        **metrics
    })

validation_results = pd.DataFrame(validation_results)

# Final test evaluation
test_results = []

for name, column in baselines.items():
    metrics = calculate_metrics(
        test["Demand"],
        test[column]
    )

    test_results.append({
        "Baseline": name,
        **metrics
    })

test_results = pd.DataFrame(test_results)

# Display results
print("\nVALIDATION RESULTS")
print(validation_results.round(4).to_string(index=False))

print("\nFINAL TEST RESULTS")
print(test_results.round(4).to_string(index=False))

# Plot one test week (first week testing)
START_WEEK = "2014-05-05"

week_start = pd.Timestamp(START_WEEK, tz="UTC")
week_end = week_start + pd.Timedelta(days=7)

week = test.loc[
    (test.index >= week_start) &
    (test.index < week_end)
].copy()

if not week.empty:

    # Convert index to timezone-naive dates for Matplotlib
    dates = week.index.tz_convert("UTC").tz_localize(None)

    fig, ax = plt.subplots(figsize=(16, 7))

    ax.plot(dates, week["Demand"], label="Actual demand")
    ax.plot(dates, week["lag1"], label="Naive (lag-1)")
    ax.plot(dates, week["lag_24"], label="Seasonal naive (lag-24)")
    ax.plot(dates, week["moving_average_24h"],
            label="Moving average (24h)")

    ax.set_title("Actual demand vs baseline forecasts")
    ax.set_xlabel("Date")
    ax.set_ylabel("Electricity demand (kW)")

    # Show one date every two days
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    ax.xaxis.set_minor_locator(NullLocator())

    ax.set_xlim(
        week_start.tz_localize(None),
        week_end.tz_localize(None)
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    plt.show()

else:
    print("No observations found for the selected week.")


#==========================
#       Exercise 4
#==========================

# Actual demand and seasonal naive forecasts
actual = test["Demand"].to_numpy()
forecast = test["lag_24"].to_numpy()

# Remove missing values
mask = np.isfinite(actual) & np.isfinite(forecast)
actual = actual[mask]
forecast = forecast[mask]

# RMSE
rmse = np.sqrt(np.mean((actual - forecast) ** 2))

# Normalize using training demand standard deviation
train_std = train["Demand"].std()
nrmse = (rmse / train_std) * 100

print(f"Seasonal naive (lag-24) nRMSE: {nrmse:.2f}%")
