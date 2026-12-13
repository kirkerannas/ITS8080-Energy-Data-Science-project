import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load and prepare the dataset

df = pd.read_csv("261972_training.csv")

# Handle the column names used in your earlier code
time_col = "datetime" if "datetime" in df.columns else "timestamp"
target_col = "electricity" if "electricity" in df.columns else "Demand"

df[time_col] = pd.to_datetime(df[time_col], utc=True)
df = df.set_index(time_col).sort_index()
df = df.asfreq("h")

# Interpolate the missing hourly target value
y = df[target_col].interpolate(method="time")

# Select all numeric exogenous features, excluding the target
exog_cols = [
    col for col in df.select_dtypes(include=np.number).columns
    if col not in ["Demand", "electricity"]
]

print("Exogenous features used:")
print(exog_cols)


# 2. Create lagged target and exogenous features

X = df[exog_cols].copy()

# Previous hour's electricity demand
X["lag1"] = y.shift(1)

# Hour of the day (0-23), encoded cyclically
X["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
X["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

# Combine features and target
data = X.copy()
data["target"] = y

# Remove rows with missing values
data = data.dropna()

feature_cols = X.columns.tolist()

print("Features used:")
print(feature_cols)


# 3. Split chronologically

train_end = pd.Timestamp("2014-03-03", tz="UTC")
validation_end = pd.Timestamp("2014-05-05", tz="UTC")
test_end = pd.Timestamp("2014-07-01", tz="UTC")

train_data = data.loc[data.index < train_end]

validation_data = data.loc[
    (data.index >= train_end) &
    (data.index < validation_end)
]

test_data = data.loc[
    (data.index >= validation_end) &
    (data.index < test_end)
]

print("\nDataset sizes:")
print("Training:", len(train_data))
print("Validation:", len(validation_data))
print("Test:", len(test_data))

# Use the initial training standard deviation for NRMSE
train_std = train_data["target"].std()

# 4. Define evaluation function

def evaluate(actual, predicted):
    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    nrmse = rmse / train_std * 100

    return mae, nrmse

# 5. Train the model on training data

ml_model = HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

ml_model.fit(
    train_data[feature_cols],
    train_data["target"]
)

# 6. Evaluate on validation data

validation_predictions = ml_model.predict(
    validation_data[feature_cols]
)

val_mae, val_nrmse = evaluate(
    validation_data["target"],
    validation_predictions
)

print("\nValidation results:")
print(f"MAE: {val_mae:.4f}")
print(f"NRMSE: {val_nrmse:.3f}%")

# 7. Retrain on training + validation data

train_validation = pd.concat([
    train_data,
    validation_data
])

final_model = HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

final_model.fit(
    train_validation[feature_cols],
    train_validation["target"]
)

# 8. Evaluate on the test period

test_predictions = final_model.predict(
    test_data[feature_cols]
)

test_mae, test_nrmse = evaluate(
    test_data["target"],
    test_predictions
)

print("\nFinal test results:")
print(f"MAE: {test_mae:.4f}")
print(f"NRMSE: {test_nrmse:.3f}%")

# 9. Display results in a table

results = pd.DataFrame({
    "Period": ["Validation", "Test"],
    "MAE": [val_mae, test_mae],
    "NRMSE (%)": [val_nrmse, test_nrmse]
})

print("\nMachine learning model results:")
print(results.to_string(index=False))


#========================
#       Exercise 1
#========================

# Exogenous features from the dataset
exog_cols = [
    col for col in df.select_dtypes(include=np.number).columns
    if col not in ["Demand", "electricity"]
]

X = df[exog_cols].copy()

# Add previous hour's electricity demand
X["lag1"] = y.shift(1)

# Target variable
data = X.copy()
data["target"] = y

data = data.dropna(subset=["target", "lag1"])

feature_cols = X.columns.tolist()

from sklearn.ensemble import HistGradientBoostingRegressor

ml_model = HistGradientBoostingRegressor(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

ml_model.fit(
    train_data[feature_cols],
    train_data["target"]
)


#========================
#       Exercise 2
#========================

# Fixed hyperparameters
model_params = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 42
}

# Features and target
feature_cols = [col for col in train_data.columns if col != "target"]

X_train = train_data[feature_cols]
y_train = train_data["target"]

X_val = validation_data[feature_cols]
y_val = validation_data["target"]

# Use the same normalisation denominator for every model
train_std = y_train.std()

def evaluate_features(features):
    model = HistGradientBoostingRegressor(**model_params)
    model.fit(X_train[features], y_train)

    predictions = model.predict(X_val[features])

    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    nrmse = rmse / train_std * 100

    return mae, nrmse

# Full model with all features
full_mae, full_nrmse = evaluate_features(feature_cols)

results = []

# Remove one feature at a time
for feature in feature_cols:
    remaining_features = [col for col in feature_cols if col != feature]

    mae, nrmse = evaluate_features(remaining_features)

    results.append({
        "Removed feature": feature,
        "MAE without feature": mae,
        "NRMSE without feature (%)": nrmse,
        "MAE increase": mae - full_mae,
        "NRMSE increase (pp)": nrmse - full_nrmse
    })

results_df = pd.DataFrame(results)

# Largest performance deterioration first
results_df = results_df.sort_values(
    "NRMSE increase (pp)", ascending=False
)

print(f"Full model MAE: {full_mae:.4f}")
print(f"Full model NRMSE: {full_nrmse:.3f}%")
print("\nFeature contribution:")
print(results_df.to_string(index=False))
