#======================
#     Exercise 1
#======================
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning

plt.rcParams.update({"figure.figsize": (10, 4), "axes.grid": True})
pd.set_option("display.precision", 3)

print("Ready to analyse electricity demand data")

# Load the dataset
raw = pd.read_csv("261972_training.csv")

# TODO 1: Rename columns
df = raw.rename(columns={
    "timestamp": "datetime",
    "Demand": "electricity"
})

# TODO 2: Convert datetime and electricity to correct types
df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
df["electricity"] = pd.to_numeric(df["electricity"], errors="coerce")

df = df.dropna(subset=["datetime", "electricity"])
df = df.sort_values("datetime").drop_duplicates(subset="datetime")

# TODO 3: Use datetime index, select electricity and make hourly frequency explicit
y = df.set_index("datetime")["electricity"].asfreq("h")

print(y.head())
print("Observations:", len(y))
print("Period:", y.index.min(), "to", y.index.max())
print("Missing hours:", y.isna().sum())

# Fill the missing hourly observation
y = y.interpolate(method="time")

print("Missing hours after interpolation:", y.isna().sum())

assert y.notna().all(), "Inspect missing hours before modeling"
assert y.index.is_monotonic_increasing

# Select the historical period used for model development
series = y.loc["2013-07-01":"2014-03-02"].copy()

assert len(series) >= 40, "The selected window should contain several observations"


# Augmented Dickey-Fuller test
def adf_report(x, label):
    x = pd.Series(x).dropna()

    statistic, pvalue, usedlag, nobs, critical, *_ = adfuller(
        x, autolag="AIC"
    )

    return {
        "series": label,
        "ADF statistic": statistic,
        "p-value": pvalue,
        "lags": usedlag,
        "decision @ 5%": (
            "reject unit root" if pvalue < 0.05
            else "cannot reject unit root"
        )
    }


print(pd.DataFrame([
    adf_report(series, "Original")
]).to_string(index=False))


# TODO: Get the p-value for the original series
p_original = adfuller(series, autolag="AIC")[1]

print("p-value:", p_original)
print(
    "Decision:",
    "Reject H0" if p_original < 0.05
    else "Cannot reject H0"
)


#======================
#     Exercise 2
#======================

signal = series

# Create alternative transformations
transforms = {
    "Original": series,
    "First difference": series.diff().dropna(),
    "Daily seasonal difference": series.diff(24).dropna()
}


# Compute lag-4 autocorrelation of the original series
lag4_corr = series.autocorr(lag=4)
print("Original lag-4 autocorrelation:", round(lag4_corr, 3))


# Interactive comparison of transformations
try:
    from ipywidgets import interact, Dropdown, IntSlider

    def show_lags(transformation="Original", n_lags=24):
        data = transforms[transformation]
        n_lags = min(n_lags, (len(data) - 1) // 2)

        fig, axs = plt.subplots(1, 2, figsize=(11, 3))

        plot_acf(data, lags=n_lags, zero=False, ax=axs[0])
        plot_pacf(data, lags=n_lags, method="ywm", ax=axs[1])

        axs[0].set_title(transformation + " | ACF")
        axs[1].set_title(transformation + " | PACF")
        axs[0].set_xlabel("Lag (hours)")
        axs[0].set_ylabel("Autocorrelation")
        axs[1].set_xlabel("Lag (hours)")
        axs[1].set_ylabel("Partial autocorrelation")

        plt.tight_layout()
        plt.show()

    interact(
        show_lags,
        transformation=Dropdown(
            options=list(transforms),
            value="Original"
        ),
        n_lags=IntSlider(value=24, min=4, max=48, step=4)
    )

except ImportError:
    print("Optional widgets unavailable. Static ACF/PACF plots above are enough.")

#======================
#     Exercise 3
#======================

# Choose two ARMA-family models
# AR(1) is based on the PACF plot.
# ARMA(2,1) is used as a comparison model.

candidate_orders = {
    "AR(1)": (1, 0, 0),
    "ARMA(2,1)": (2, 0, 1)
}

fits = {}

for name, order in candidate_orders.items():

    # Create and fit the model using the training series
    model = SARIMAX(
        series,
        order=order,
        trend="c",
        enforce_stationarity=True,
        enforce_invertibility=True
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        result = model.fit(disp=False, maxiter=200)

    fits[name] = result

    converged = result.mle_retvals.get("converged", True)

    print(
        f"{name} | "
        f"AIC={result.aic:.2f} | "
        f"BIC={result.bic:.2f} | "
        f"Converged={converged}"
    )


# Compare the two fitted models
comparison = pd.DataFrame({
    "AIC": {
        name: result.aic for name, result in fits.items()
    },
    "BIC": {
        name: result.bic for name, result in fits.items()
    }
})

print("\nModel comparison:")
print(comparison.round(3))


# Select the model with the lowest AIC
best_name = comparison["AIC"].idxmin()
best_fit = fits[best_name]

print("\nSelected model based on AIC:", best_name)


# Display the summary of each model
for name, result in fits.items():
    print(f"\n--- {name} summary ---")
    print(result.summary())

#======================
#     Exercise 4 
#======================
print("")
print("Exercise 4")


train = y.loc["2013-07-01":"2014-03-02"].copy()
validation = y.loc["2014-03-03":"2014-05-04"].copy()

train_std = train.std()

assert train.notna().all()
assert validation.notna().all()
assert train.index.is_monotonic_increasing
assert validation.index.is_monotonic_increasing


# 2. Define evaluation metrics
def evaluate(actual, predicted):

    actual = pd.Series(actual)
    predicted = pd.Series(predicted, index=actual.index)

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    nrmse = (rmse / train_std) * 100

    return {
        "MAE": mae,
        "NRMSE (%)": nrmse
    }


# Store all results in one dictionary
scores = {}


# 3. In-sample evaluation
for name, result in fits.items():

    fitted = pd.Series(
        result.fittedvalues,
        index=train.index
    )

    # Exclude initial observations affected by model initialization
    burn = int(result.loglikelihood_burn)

    actual_in = train.iloc[burn:]
    predicted_in = fitted.iloc[burn:]

    scores[name + " - In-sample"] = evaluate(
        actual_in,
        predicted_in
    )

# 4. Walk-forward evaluation

for name, fitted_model in fits.items():

    current_model = fitted_model
    predictions = []

    for timestamp in validation.index:

        # Forecast the next hour
        forecast = current_model.get_forecast(steps=1)
        prediction = forecast.predicted_mean.iloc[0]

        predictions.append(prediction)

        # Add the actual observation as a Series
        actual_value = validation.loc[timestamp]

        new_observation = pd.Series(
            [actual_value],
            index=pd.DatetimeIndex([timestamp]),
            name="electricity"
        )

        # Update the model with the new observation
        current_model = current_model.append(
            new_observation,
            refit=False
        )

    predictions = pd.Series(
        predictions,
        index=validation.index
    )

    scores[name + " - Walk-forward"] = evaluate(
        validation,
        predictions
    )


    scores[name + " - Walk-forward"] = evaluate(
        validation,
        predictions
    )


# 5. Task 7 baseline models

# Naive baseline: previous hour
naive = y.shift(1).loc[validation.index]

# Seasonal naive baseline: same hour on the previous day
seasonal_naive = y.shift(24).loc[validation.index]

# Moving average baseline: average of the previous 24 hours
moving_average = (
    y.shift(1)
    .rolling(window=24)
    .mean()
    .loc[validation.index]
)

scores["Naive - lag 1"] = evaluate(validation, naive)

scores["Seasonal naive - lag 24"] = evaluate(
    validation, seasonal_naive
)

scores["Moving average - 24 hours"] = evaluate(
    validation, moving_average
)


# 6. Display one comparison table
scoreboard = pd.DataFrame(scores).T

print("\nExercise 4: Model performance comparison")
print(scoreboard.round(3).to_string())

# Identify the best walk-forward model
walk_forward_rows = [
    row for row in scoreboard.index
    if "Walk-forward" in row
]

print("\nBest ARMA model in walk-forward evaluation:")
print(
    scoreboard.loc[walk_forward_rows, "NRMSE (%)"]
    .idxmin()
)

# Identify the best baseline
baseline_rows = [
    "Naive - lag 1",
    "Seasonal naive - lag 24",
    "Moving average - 24 hours"
]

print("\nBest baseline:")
print(
    scoreboard.loc[baseline_rows, "NRMSE (%)"]
    .idxmin()
)


# ======================
#     Exercise 6
# ======================

# Prepare training data
train = train.asfreq("h")
validation = validation.asfreq("h")

train_exog = train.shift(1).dropna().to_frame("lag1")
train_aligned = train.loc[train_exog.index]

# Check the index
print(type(train_aligned.index))
print(train_aligned.index)
print(train_aligned.index.freq)
print(train_exog.index.equals(train_aligned.index))

validation_exog = (
    y.shift(1).loc[validation.index].to_frame("lag1")
)

# Fit base AR(1) on aligned observations
base_model = SARIMAX(
    train_aligned,
    order=(1, 0, 0),
    trend="c",
    enforce_stationarity=True,
    enforce_invertibility=True
).fit(disp=False, maxiter=200)

# Fit AR(1) with lag-1 exogenous feature
exog_model = SARIMAX(
    train_aligned,
    exog=train_exog,
    order=(1, 0, 0),
    trend="c",
    enforce_stationarity=True,
    enforce_invertibility=True
).fit(disp=False, maxiter=200)



# 4. Rolling one-hour-ahead walk-forward forecasts

def walk_forward(model, validation_values, validation_features=None):
    current_model = model
    predictions = []

    for i in range(len(validation_values)):
        timestamp = validation_values.index[i]

        if validation_features is not None:
            x_next = validation_features.iloc[[i]]
            forecast_result = current_model.get_forecast(
                steps=1,
                exog=x_next
            )
        else:
            forecast_result = current_model.get_forecast(steps=1)

        predictions.append(float(forecast_result.predicted_mean.iloc[0]))

        # Add the actual observation using its original timestamp
        actual = validation_values.iloc[i]
        new_observation = pd.Series(
            [actual],
            index=pd.DatetimeIndex([timestamp], freq="h"),
            name=train_aligned.name
        )

        if validation_features is not None:
            current_model = current_model.extend(
                new_observation,
                exog=validation_features.iloc[[i]]
            )
        else:
            current_model = current_model.extend(new_observation)

    return pd.Series(predictions, index=validation_values.index)



# 5. Generate forecasts

base_forecast = walk_forward(
    base_model,
    validation
)

exog_forecast = walk_forward(
    exog_model,
    validation,
    validation_exog
)

train_std = train.std()

def evaluate(actual, predicted):
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    nrmse = rmse / train_std * 100
    return mae, nrmse

base_mae, base_nrmse = evaluate(validation, base_forecast)
exog_mae, exog_nrmse = evaluate(validation, exog_forecast)

results = pd.DataFrame({
    "Model": ["AR(1)", "AR(1) + lag-1"],
    "MAE": [base_mae, exog_mae],
    "NRMSE (%)": [base_nrmse, exog_nrmse]
})

print(results.to_string(index=False))

print("\nChange after adding lag-1:")
print(f"MAE change: {exog_mae - base_mae:.4f}")
print(f"NRMSE change: {exog_nrmse - base_nrmse:.4f} percentage points")
