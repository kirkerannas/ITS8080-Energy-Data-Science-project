#====================
#   Exercise 1
#====================
#        A
#====================
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from sklearn.ensemble import HistGradientBoostingRegressor


df = pd.read_csv("261972_forecast.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df["Demand"] = pd.to_numeric(df["Demand"], errors="coerce")


df = df.dropna(subset=["timestamp", "Demand"])
df = df.sort_values("timestamp")
df = df.drop_duplicates(subset="timestamp", keep="last")
df = df.set_index("timestamp")

demand = df["Demand"].asfreq("h")
demand = demand.interpolate(method="time").ffill().bfill()

print("Number of observations:", len(demand))
print(demand.describe())


# Lag variables
lags = [1, 2, 3, 24, 48, 72]

def create_features(history, timestamp):

    values = np.asarray(history)

    features = {}

    for lag in lags:
        features[f"lag_{lag}"] = values[-lag]

    # Rolling statistics
    features["rolling_mean_24"] = np.mean(values[-24:])
    features["rolling_std_24"] = np.std(values[-24:])

    # Hour of day
    features["hour_sin"] = np.sin(
        2 * np.pi * timestamp.hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * timestamp.hour / 24
    )

    # Day of week
    features["dow_sin"] = np.sin(
        2 * np.pi * timestamp.dayofweek / 7
    )

    features["dow_cos"] = np.cos(
        2 * np.pi * timestamp.dayofweek / 7
    )

    return features

X = []
y = []

values = demand.values
timestamps = demand.index

for i in range(max(lags), len(values)):

    X.append(
        create_features(
            values[:i],
            timestamps[i]
        )
    )

    y.append(values[i])

X = pd.DataFrame(X)
y = np.array(y)

print("Training features:", X.shape)
print("Training targets:", y.shape)

model = make_pipeline(
    StandardScaler(),
    HuberRegressor(
        epsilon=1.5,
        alpha=0.0001,
        max_iter=2000
    )
)

model.fit(X, y)


# Initialize historical observations
history = list(values)

last_timestamp = timestamps[-1]

forecast_results = []

# Forecast 7 days
for day in range(1, 8):

    daily_forecast = []

    # Forecast 24 hours
    for hour in range(24):

        next_timestamp = last_timestamp + pd.Timedelta(hours=1)

        X_next = pd.DataFrame([
            create_features(history, next_timestamp)
        ])

        prediction = model.predict(X_next)[0]
        prediction = max(0, prediction)

        daily_forecast.append(prediction)

        forecast_results.append({
            "timestamp": next_timestamp,
            "forecast_demand": prediction,
            "forecast_day": day
        })
        
        history.append(prediction)

        last_timestamp = next_timestamp

    print(f"Day {day}: 24 hourly forecasts completed.")

forecast_df = pd.DataFrame(forecast_results)

print(forecast_df.head())
print("Total forecasts:", len(forecast_df))

plt.figure(figsize=(15, 6))

plt.plot(
    forecast_df["timestamp"],
    forecast_df["forecast_demand"],
    label="Forecast Demand",
    color="purple"
)

plt.title("7-Day hourly demand forecast")
plt.xlabel("Date")
plt.ylabel("Electricity demand (kW)")

plt.gca().xaxis.set_major_formatter(
    plt.matplotlib.dates.DateFormatter("%d.%m.%Y")
)

plt.gcf().autofmt_xdate()
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

daily_summary = forecast_df.groupby("forecast_day")[
    "forecast_demand"
].agg(["mean", "min", "max", "sum"])

print(daily_summary)

#====================
#        B
#===================

train = demand.iloc[:-24]
test = demand.iloc[-24:]


X_train = []
y_train = []

for i in range(max(lags), len(train)):

    X_train.append(
        create_features(
            train.values[:i],
            train.index[i]
        )
    )

    y_train.append(train.values[i])

X_train = pd.DataFrame(X_train)
y_train = np.array(y_train)

model = make_pipeline(
    StandardScaler(),
    HuberRegressor(
        epsilon=1.5,
        alpha=0.0001,
        max_iter=2000
    )
)

model.fit(X_train, y_train)

# Recursive forecasting

history = list(train.values)

predictions = []

last_timestamp = train.index[-1]

for h in range(24):

    next_timestamp = last_timestamp + pd.Timedelta(hours=1)

    X_next = pd.DataFrame([
        create_features(history, next_timestamp)
    ])

    prediction = model.predict(X_next)[0]

    prediction = max(0, prediction)

    predictions.append(prediction)

    history.append(prediction)

    last_timestamp = next_timestamp


# Compare actual and predicted demand

results = pd.DataFrame({
    "Actual": test.values,
    "Predicted": predictions
})

results["Horizon"] = range(1, 25)

results["Error"] = (
    results["Actual"] - results["Predicted"]
)

results["Absolute_Error"] = abs(results["Error"])

print(results)

MAE = mean_absolute_error(
    results["Actual"],
    results["Predicted"]
)

RMSE = np.sqrt(
    mean_squared_error(
        results["Actual"],
        results["Predicted"]
    )
)

print("MAE:", MAE)
print("RMSE:", RMSE)


# Plot actual vs predicted demand

plt.figure(figsize=(12, 5))

plt.plot(
    results["Horizon"],
    results["Actual"],
    label="Actual Demand",
    marker="o"
)

plt.plot(
    results["Horizon"],
    results["Predicted"],
    label="Predicted Demand",
    marker="o"
)

plt.xlabel("Forecast Horizon (hours)")
plt.ylabel("Demand")
plt.title("Recursive Forecast: Actual vs Predicted")

plt.legend()
plt.grid(True)
plt.show()


# Calculating average error for different horizons

results["Horizon_Group"] = pd.cut(
    results["Horizon"],
    bins=[0, 6, 12, 18, 24],
    labels=["1-6 hours", "7-12 hours",
            "13-18 hours", "19-24 hours"]
)

error_summary = results.groupby(
    "Horizon_Group",
    observed=False
)["Absolute_Error"].mean()

print("Average forecasting error by horizon:")
print(error_summary)


#====================
#        c
#===================

y = demand.copy()

assert y.notna().all(), "Demand contains missing values"
assert y.index.is_monotonic_increasing, "Timestamps are not sorted"

split_point = int(len(y) * 0.8)

train = y.iloc[:split_point]
validation = y.iloc[split_point:]

train_std = train.std()

if train_std == 0:
    raise ValueError("Training demand has zero standard deviation.")


def evaluate(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    nrmse = rmse / train_std * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "NRMSE (%)": nrmse
    }


# COMPARE AR(1) AND ARMA(2,1)


candidate_orders = {
    "AR(1)": (1, 0, 0),
    "ARMA(2,1)": (2, 0, 1)
}

statistical_scores = {}

for name, order in candidate_orders.items():

    model = SARIMAX(
        train,
        order=order,
        trend="c",
        enforce_stationarity=True,
        enforce_invertibility=True
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fitted = model.fit(disp=False, maxiter=200)

    current_model = fitted
    predictions = []

    # One-hour-ahead walk-forward validation
    for timestamp in validation.index:

        prediction = float(
            current_model.get_forecast(steps=1)
            .predicted_mean.iloc[0]
        )

        predictions.append(prediction)

        actual_value = pd.Series(
            [validation.loc[timestamp]],
            index=pd.DatetimeIndex([timestamp]),
            name="Demand"
        )

        current_model = current_model.append(
            actual_value,
            refit=False
        )

    predictions = pd.Series(
        predictions,
        index=validation.index
    )

    statistical_scores[name] = evaluate(
        validation, predictions
    )

    print(
        f"{name}: AIC={fitted.aic:.3f}, "
        f"Validation NRMSE="
        f"{statistical_scores[name]['NRMSE (%)']:.3f}%"
    )

best_statistical_name = min(
    statistical_scores,
    key=lambda name: statistical_scores[name]["NRMSE (%)"]
)

best_order = candidate_orders[best_statistical_name]

print("\nBest statistical model:", best_statistical_name)


# CREATE ML FEATURES

def create_ml_features(series):

    features = pd.DataFrame(index=series.index)

    features["lag1"] = series.shift(1)

    features["hour_sin"] = np.sin(
        2 * np.pi * series.index.hour / 24
    )

    features["hour_cos"] = np.cos(
        2 * np.pi * series.index.hour / 24
    )

    return features


ml_data = create_ml_features(y)
ml_data["target"] = y
ml_data = ml_data.dropna()

feature_cols = ["lag1", "hour_sin", "hour_cos"]

ml_train = ml_data.loc[
    ml_data.index.isin(train.index)
]

ml_validation = ml_data.loc[
    ml_data.index.isin(validation.index)
]

ml_params = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 42
}

ml_model = HistGradientBoostingRegressor(**ml_params)

ml_model.fit(
    ml_train[feature_cols],
    ml_train["target"]
)

ml_validation_predictions = ml_model.predict(
    ml_validation[feature_cols]
)

ml_validation_scores = evaluate(
    ml_validation["target"],
    ml_validation_predictions
)

print("\nTask 9 ML validation results:")
print(pd.Series(ml_validation_scores).round(4))

# 5. COMPARE VALIDATION PERFORMANCE

scoreboard = pd.DataFrame({
    name: scores
    for name, scores in statistical_scores.items()
})

scoreboard["HistGradientBoosting"] = ml_validation_scores
scoreboard = scoreboard.T

print("\nVALIDATION MODEL COMPARISON")
print(scoreboard.round(4).to_string())

best_overall_name = scoreboard["NRMSE (%)"].idxmin()

print("\nBest model based on validation NRMSE:")
print(best_overall_name)

final_statistical_model = SARIMAX(
    y,
    order=best_order,
    trend="c",
    enforce_stationarity=True,
    enforce_invertibility=True
).fit(disp=False, maxiter=200)

forecast_steps = 7 * 24

statistical_forecast = (
    final_statistical_model
    .get_forecast(steps=forecast_steps)
    .predicted_mean
)


final_ml_model = HistGradientBoostingRegressor(**ml_params)

final_ml_model.fit(
    ml_data[feature_cols],
    ml_data["target"]
)


future_index = pd.date_range(
    start=y.index[-1] + pd.Timedelta(hours=1),
    periods=forecast_steps,
    freq="h"
)

history = list(y.values)
ml_predictions = []

for timestamp in future_index:

    X_next = pd.DataFrame(
        [[
            history[-1],
            np.sin(2 * np.pi * timestamp.hour / 24),
            np.cos(2 * np.pi * timestamp.hour / 24)
        ]],
        columns=feature_cols
    )

    prediction = float(
        final_ml_model.predict(X_next)[0]
    )

    ml_predictions.append(prediction)
    history.append(prediction)



# COMBINE FORECASTS


forecast_df = pd.DataFrame({
    "timestamp": future_index,
    "statistical_forecast": np.asarray(statistical_forecast),
    "ml_forecast": ml_predictions
})

forecast_df["combined_forecast"] = (
    forecast_df["statistical_forecast"]
    + forecast_df["ml_forecast"]
) / 2

forecast_df["forecast_day"] = (
    (forecast_df.index // 24) + 1
)

print("\n7-DAY FORECAST")
print(forecast_df.head(10).to_string(index=False))

# PLOT THE FORECASTS
plt.figure(figsize=(15, 6))

plt.plot(
    forecast_df["timestamp"],
    forecast_df["statistical_forecast"],
    label=best_statistical_name,
    linewidth=1.5
)

plt.plot(
    forecast_df["timestamp"],
    forecast_df["ml_forecast"],
    label="Machine learning",
    linewidth=1.5
)

plt.plot(
    forecast_df["timestamp"],
    forecast_df["combined_forecast"],
    label="Combined forecast",
    linewidth=2,
    linestyle="--"
)

plt.title("7-Day hourly demand forecast")
plt.xlabel("Date")
plt.ylabel("Demand (kW)")

plt.gca().xaxis.set_major_formatter(
    plt.matplotlib.dates.DateFormatter("%d.%m.%Y")
)

plt.gcf().autofmt_xdate()
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


daily_summary = forecast_df.groupby("forecast_day")[
    [
        "statistical_forecast",
        "ml_forecast",
        "combined_forecast"
    ]
].agg(["mean", "min", "max", "sum"])

print("\nDAILY FORECAST SUMMARY")
print(daily_summary.round(3).to_string())


#====================
#    Exercise 2
#====================

# PREPARE TRAINING AND TEST DATA

train = y.iloc[:-24].copy()
test = y.iloc[-24:].copy()


if len(y) <= 48:
    raise ValueError("Not enough observations for this evaluation.")

stat_model = SARIMAX(
    train,
    order=best_order,
    trend="c",
    enforce_stationarity=True,
    enforce_invertibility=True
)

stat_fit = stat_model.fit(disp=False, maxiter=200)

stat_forecast = stat_fit.get_forecast(
    steps=24
).predicted_mean

ml_train_data = create_ml_features(train)
ml_train_data["target"] = train
ml_train_data = ml_train_data.dropna()

ml_test_features = pd.DataFrame(index=test.index)

history = list(train.values)
ml_predictions = []

for timestamp in test.index:

    X_next = pd.DataFrame(
        [[
            history[-1],
            np.sin(2 * np.pi * timestamp.hour / 24),
            np.cos(2 * np.pi * timestamp.hour / 24)
        ]],
        columns=feature_cols
    )

    prediction = float(final_ml_model.predict(X_next)[0])

    ml_predictions.append(prediction)
    history.append(prediction)

ml_forecast = pd.Series(
    ml_predictions,
    index=test.index
)


# Naive: previous hour
naive_forecast = []

# Seasonal naive: same hour on previous day
seasonal_forecast = []

# Moving average: average of previous 24 hours
moving_average_forecast = []

history = list(train.values)

for timestamp in test.index:

    naive_forecast.append(history[-1])

    seasonal_forecast.append(history[-24])

    moving_average_forecast.append(
        np.mean(history[-24:])
    )

    history.append(test.loc[timestamp])


naive_forecast = pd.Series(
    naive_forecast, index=test.index
)

seasonal_forecast = pd.Series(
    seasonal_forecast, index=test.index
)

moving_average_forecast = pd.Series(
    moving_average_forecast, index=test.index
)


predictions = pd.DataFrame({
    "Statistical model": stat_forecast.values,
    "ML model": ml_forecast.values,
    "Naive (lag-1)": naive_forecast.values,
    "Seasonal naive (lag-24)": seasonal_forecast.values,
    "Moving average (24h)": moving_average_forecast.values
}, index=test.index)

# ERROR FOR EACH HORIZON
errors = pd.DataFrame(index=range(1, 25))
errors.index.name = "Horizon (hours)"

for model_name in predictions.columns:

    errors[model_name] = np.abs(
        test.values - predictions[model_name].values
    )

print("\nABSOLUTE ERROR FOR EACH FORECAST HORIZON")
print(errors.round(4).to_string())

# Calculate average error across all 24 horizons
mae_comparison = errors.mean().sort_values()

print("\nAVERAGE MAE OVER 24 HOURS")
print(mae_comparison.round(4).to_string())

#PLOT ERROR CURVES

plt.figure(figsize=(13, 6))

for model_name in errors.columns:
    plt.plot(
        errors.index,
        errors[model_name],
        marker="o",
        markersize=4,
        label=model_name
    )

plt.title("Forecast error by horizon step")
plt.xlabel("Forecast horizon (hours)")
plt.ylabel("Absolute error")

plt.xticks(range(1, 25))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# PLOT CUMULATIVE MAE BY HORIZON


cumulative_mae = errors.expanding().mean()

plt.figure(figsize=(13, 6))

for model_name in cumulative_mae.columns:
    plt.plot(
        cumulative_mae.index,
        cumulative_mae[model_name],
        marker="o",
        markersize=4,
        label=model_name
    )

plt.title("Cumulative MAE as Forecast Horizon Increases")
plt.xlabel("Forecast horizon (hours)")
plt.ylabel("Cumulative MAE")

plt.xticks(range(1, 25))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#====================
#    Exercise 3
#====================
train_df = pd.read_csv("261972_training.csv")

train_df["timestamp"] = pd.to_datetime(
    train_df["timestamp"], utc=True
)
train_df["Demand"] = pd.to_numeric(
    train_df["Demand"], errors="coerce"
)

train_df = train_df.dropna(subset=["timestamp", "Demand"])
train_df = train_df.sort_values("timestamp")
train_df = train_df.drop_duplicates(
    subset="timestamp", keep="last"
)

train_demand = (
    train_df.set_index("timestamp")["Demand"]
    .asfreq("h")
    .interpolate(method="time")
    .ffill()
    .bfill()
)

test = demand.copy()

if len(test) != 168:
    raise ValueError(
        f"Expected 168 actual hourly observations, got {len(test)}"
    )
expected_start = train_demand.index[-1] + pd.Timedelta(hours=1)

if test.index[0] != expected_start:
    raise ValueError(
        f"Training data ends at {train_demand.index[-1]}, "
        f"but test data starts at {test.index[0]}. "
        "Check whether the two datasets cover consecutive hours."
    )

candidate_orders = {
    "AR(1)": (1, 0, 0),
    "ARMA(2,1)": (2, 0, 1)
}

fitted_models = {}

for name, order in candidate_orders.items():

    model = SARIMAX(
        train_demand,
        order=order,
        trend="c",
        enforce_stationarity=True,
        enforce_invertibility=True
    )

    fitted_models[name] = model.fit(
        disp=False,
        maxiter=200
    )

best_statistical_name = min(
    fitted_models,
    key=lambda name: fitted_models[name].aic
)

best_statistical_model = fitted_models[best_statistical_name]

print("Best statistical model:", best_statistical_name)

# Forecast 168 hours (7 days)
best_forecast = best_statistical_model.get_forecast(
    steps=168
).predicted_mean

best_forecast = pd.Series(
    best_forecast.to_numpy(),
    index=test.index
)

# Seasonal naive baseline (lag-24)
last_day = train_demand.iloc[-24:].to_numpy()

seasonal_forecast = pd.Series(
    np.tile(last_day, 7),
    index=test.index
)

# Calculate absolute errors
results = pd.DataFrame({
    "Actual": test,
    "Best statistical model": best_forecast,
    "Seasonal naive": seasonal_forecast
})

results["Statistical error"] = (
    results["Actual"] - results["Best statistical model"]
).abs()

results["Seasonal naive error"] = (
    results["Actual"] - results["Seasonal naive"]
).abs()

# Calculate daily MAE
daily_results = results.resample("D").agg({
    "Statistical error": "mean",
    "Seasonal naive error": "mean"
})

daily_results["Result"] = np.where(
    daily_results["Statistical error"]
    < daily_results["Seasonal naive error"],
    "WON",
    np.where(
        daily_results["Statistical error"]
        > daily_results["Seasonal naive error"],
        "LOST",
        "TIE"
    )
)

daily_results["MAE difference"] = (
    daily_results["Statistical error"]
    - daily_results["Seasonal naive error"]
)

print("\nDAILY COMPARISON")
print(daily_results.round(4).to_string())

# 8. Overall comparison
print("\nOVERALL MAE")
print(
    "Statistical model:",
    round(results["Statistical error"].mean(), 4)
)
print(
    "Seasonal naive:",
    round(results["Seasonal naive error"].mean(), 4)
)

print("\nNumber of days won:")
print((daily_results["Result"] == "WON").sum())

print("Number of days lost:")
print((daily_results["Result"] == "LOST").sum())

print("Number of ties:")
print((daily_results["Result"] == "TIE").sum())


# Examine days when the statistical model lost
lost_days = daily_results[
    daily_results["Result"] == "LOST"
].index

for day in lost_days:

    print(f"\n--- Lost day: {day.date()} ---")

    day_data = results[
        results.index.date == day.date()
    ]

    print(day_data.round(4).to_string())

    print(
        "\nActual demand range:",
        round(day_data["Actual"].min(), 4),
        "to",
        round(day_data["Actual"].max(), 4)
    )
    
#====================
#    Exercise 4
#====================

#Generate a 7-day forecast with 80% prediction intervals
forecast_result = best_statistical_model.get_forecast(
    steps=168
)

forecast_mean = forecast_result.predicted_mean

# 80% prediction intervals (alpha = 0.20)
confidence_intervals = forecast_result.conf_int(alpha=0.20)

forecast_mean.index = test.index
confidence_intervals.index = test.index

#Select the first forecast day (24 hours)
day_forecast = forecast_mean.iloc[:24]
day_actual = test.iloc[:24]

lower_bound = confidence_intervals.iloc[:24, 0]
upper_bound = confidence_intervals.iloc[:24, 1]

# Calculate interval width
interval_width = upper_bound - lower_bound

interval_results = pd.DataFrame({
    "Actual": day_actual,
    "Forecast": day_forecast,
    "Lower 80%": lower_bound,
    "Upper 80%": upper_bound,
    "Interval width": interval_width
})

print("\n80% PREDICTION INTERVALS – FIRST DAY")
print(interval_results.round(4).to_string())


# Plot how interval width changes with forecast horizon
plt.figure(figsize=(12, 5))

plt.plot(
    range(1, 25),
    interval_width,
    marker="o"
)

plt.title("80% prediction interval width by forecast horizon")
plt.xlabel("Forecast horizon (hours)")
plt.ylabel("Interval width")
plt.xticks(range(1, 25))
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nInterval width by horizon:")
print(interval_width.reset_index(drop=True).to_string())
