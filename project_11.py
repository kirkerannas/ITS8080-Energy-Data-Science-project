#====================
#   Exercise 1
#====================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

df = pd.read_csv("261972_optimization.csv")

df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

df = df.sort_values("timestamp").set_index("timestamp")

print(df.head())
print(df.columns.tolist())

assert len(df) == 24, "Dataset must contain 24 hourly observations."

weather_features = [
    "Temperature",
    "Pressure (hPa)",
    "Cloud_cover (%)",
    "Wind_speed_10m (km/h)",
    "Shortwave_radiation (W/m²)"
]

# Create forecasting features
def create_features(index, weather):

    X = pd.DataFrame(index=np.arange(len(index)))

    hour = index.hour.to_numpy()
    weekday = index.dayofweek.to_numpy()

    X["hour_sin"] = np.sin(2*np.pi*hour/24)
    X["hour_cos"] = np.cos(2*np.pi*hour/24)

    X["weekday_sin"] = np.sin(2*np.pi*weekday/7)
    X["weekday_cos"] = np.cos(2*np.pi*weekday/7)

    for col in weather_features:
        if col in weather.columns:
            X[col] = pd.to_numeric(
                weather[col], errors="coerce"
            ).to_numpy()

    return X.fillna(0)


X_train = create_features(df.index, df)
y_train = df["Demand"].values

model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=2.0)
)

model.fit(X_train, y_train)

# Forecast next 24 hours
future_index = pd.date_range(
    start=df.index[-1] + pd.Timedelta(hours=1),
    periods=24,
    freq="h"
)

future_weather = df[weather_features].reset_index(drop=True)

X_future = create_features(
    future_index,
    future_weather
)

forecast_demand = np.maximum(
    0,
    model.predict(X_future)
)

data = pd.DataFrame(index=future_index)

data["Demand"] = forecast_demand

data["Price"] = df["Price"].values
data["PV"] = df["pv_high"].values

print(data.round(3))

# Optimisation parameters

N = 24
DT = 1.0

PV_MAX = 5.0

BATTERY_CAPACITY = 10.0
BATTERY_POWER_MAX = 5.0

GRID_POWER_MAX = 5.0

SOC_MIN = 0.5
SOC_MAX = 9.5

SOC_INITIAL = 5.0
SOC_TERMINAL = 5.0

ROUND_TRIP_EFFICIENCY = 0.90

ETA_CH = np.sqrt(ROUND_TRIP_EFFICIENCY)
ETA_DIS = np.sqrt(ROUND_TRIP_EFFICIENCY)

SELL_FRACTION = 0.80

def optimise_hems(data):

    demand = data["Demand"].values
    price = data["Price"].values
    pv = data["PV"].values

    # Variable indices
    names = {
        "imp": 0,
        "exp": 24,
        "ch": 48,
        "dis": 72,
        "pv": 96,
        "soc": 120,
        "batt_mode": 145,
        "grid_mode": 169
    }

    TOTAL = 193

    def ix(name, t):
        return names[name] + t

    c = np.zeros(TOTAL)

    for t in range(N):
        c[ix("imp", t)] = price[t] * DT
        c[ix("exp", t)] = -SELL_FRACTION * price[t] * DT

    # Variable bounds
    lower = np.zeros(TOTAL)
    upper = np.full(TOTAL, np.inf)

    for t in range(N):

        upper[ix("imp", t)] = GRID_POWER_MAX
        upper[ix("exp", t)] = GRID_POWER_MAX

        upper[ix("ch", t)] = BATTERY_POWER_MAX
        upper[ix("dis", t)] = BATTERY_POWER_MAX

        upper[ix("pv", t)] = min(PV_MAX, pv[t])

        upper[ix("batt_mode", t)] = 1
        upper[ix("grid_mode", t)] = 1

    for t in range(N+1):

        lower[ix("soc", t)] = SOC_MIN
        upper[ix("soc", t)] = SOC_MAX

    integrality = np.zeros(TOTAL)

    for t in range(N):
        integrality[ix("batt_mode", t)] = 1
        integrality[ix("grid_mode", t)] = 1

    # Constraints
    A = lil_matrix((170, TOTAL))

    row_lb = np.full(170, -np.inf)
    row_ub = np.full(170, np.inf)

    r = 0

    for t in range(N):

        A[r, ix("imp", t)] = 1
        A[r, ix("exp", t)] = -1

        A[r, ix("dis", t)] = 1
        A[r, ix("ch", t)] = -1

        A[r, ix("pv", t)] = 1

        row_lb[r] = demand[t]
        row_ub[r] = demand[t]

        r += 1

    for t in range(N):

        A[r, ix("soc", t+1)] = 1
        A[r, ix("soc", t)] = -1

        A[r, ix("ch", t)] = -ETA_CH * DT
        A[r, ix("dis", t)] = DT / ETA_DIS

        row_lb[r] = 0
        row_ub[r] = 0

        r += 1

    for t in range(N):

        A[r, ix("ch", t)] = 1
        A[r, ix("batt_mode", t)] = -BATTERY_POWER_MAX

        row_ub[r] = 0
        r += 1

    for t in range(N):

        A[r, ix("dis", t)] = 1
        A[r, ix("batt_mode", t)] = BATTERY_POWER_MAX

        row_ub[r] = BATTERY_POWER_MAX
        r += 1

    for t in range(N):

        A[r, ix("imp", t)] = 1
        A[r, ix("grid_mode", t)] = -GRID_POWER_MAX

        row_ub[r] = 0
        r += 1

    for t in range(N):

        A[r, ix("exp", t)] = 1
        A[r, ix("grid_mode", t)] = GRID_POWER_MAX

        row_ub[r] = GRID_POWER_MAX
        r += 1

    # Initial SoC
    A[r, ix("soc", 0)] = 1

    row_lb[r] = SOC_INITIAL
    row_ub[r] = SOC_INITIAL

    r += 1

    # Terminal SoC
    A[r, ix("soc", N)] = 1

    row_lb[r] = SOC_TERMINAL
    row_ub[r] = SOC_TERMINAL

    constraints = LinearConstraint(
        A.tocsr(),
        row_lb,
        row_ub
    )

    result = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=constraints
    )

    if not result.success:
        raise RuntimeError(result.message)

    z = result.x

    out = data.copy()

    out["Grid import"] = [z[ix("imp", t)] for t in range(N)]
    out["Grid export"] = [z[ix("exp", t)] for t in range(N)]

    out["Battery charge"] = [z[ix("ch", t)] for t in range(N)]
    out["Battery discharge"] = [z[ix("dis", t)] for t in range(N)]

    out["PV used"] = [z[ix("pv", t)] for t in range(N)]

    out["SoC start"] = [z[ix("soc", t)] for t in range(N)]
    out["SoC end"] = [z[ix("soc", t+1)] for t in range(N)]

    out["PV curtailed"] = out["PV"] - out["PV used"]

    out["Hourly cost"] = (
        out["Price"] * out["Grid import"]
        - SELL_FRACTION * out["Price"] * out["Grid export"]
    ) * DT

    return out, result.fun
schedule, optimal_cost = optimise_hems(data)

print("Optimal electricity bill:", round(optimal_cost, 4))

print("\nEnergy results:")

print("Grid import:",
      schedule["Grid import"].sum(), "kWh")

print("Grid export:",
      schedule["Grid export"].sum(), "kWh")

print("PV generation used:",
      schedule["PV used"].sum(), "kWh")

print("Battery charging:",
      schedule["Battery charge"].sum(), "kWh")

print("Battery discharging:",
      schedule["Battery discharge"].sum(), "kWh")

print("Final SoC:",
      schedule["SoC end"].iloc[-1], "kWh")

print(schedule.round(3))

# Plotting results

hours = np.arange(N)

fig, axes = plt.subplots(
    4, 1,
    figsize=(12, 11),
    sharex=True
)

# Figure 1. Demand and PV
axes[0].plot(
    hours, schedule["Demand"],
    label="Forecast demand"
)

axes[0].plot(
    hours, schedule["PV"],
    label="Available PV"
)

axes[0].plot(
    hours, schedule["PV used"],
    "--",
    label="PV used"
)

axes[0].set_ylabel("Power (kW)")
axes[0].set_title("Demand and PV generation")
axes[0].legend()
axes[0].grid(True)

# Figure 2. Grid import/export
axes[1].step(
    hours, schedule["Grid import"],
    where="mid",
    label="Grid import (+)"
)

axes[1].step(
    hours, -schedule["Grid export"],
    where="mid",
    label="Grid export (-)"
)

axes[1].axhline(0, color="black")
axes[1].set_ylabel("Power (kW)")
axes[1].set_title("Grid import and export")
axes[1].legend()
axes[1].grid(True)

# Figure 3. Battery power
axes[2].step(
    hours, schedule["Battery charge"],
    where="mid",
    label="Charging (+)"
)

axes[2].step(
    hours, -schedule["Battery discharge"],
    where="mid",
    label="Discharging (-)"
)

axes[2].axhline(0, color="black")
axes[2].set_ylabel("Power (kW)")
axes[2].set_title("Battery operation")
axes[2].legend()
axes[2].grid(True)

# Figure 4. Battery state of charge
soc_values = (
    [SOC_INITIAL] +
    schedule["SoC end"].tolist()
)

axes[3].step(
    np.arange(N + 1),
    soc_values,
    where="post",
    label="Battery SoC"
)

axes[3].axhline(
    SOC_MIN,
    linestyle=":",
    label="Minimum SoC"
)

axes[3].axhline(
    SOC_MAX,
    linestyle=":",
    label="Maximum SoC"
)

axes[3].set_ylabel("Energy (kWh)")
axes[3].set_xlabel("Hour")
axes[3].set_title("Battery state of charge")
axes[3].legend()
axes[3].grid(True)

axes[3].set_xlim(0, 24)
axes[3].set_xticks(np.arange(0, 25, 2))

plt.tight_layout()
plt.show()

#====================
#   Exercise 2
#====================

data_low = data.copy()
data_low["PV"] = df["pv_low"].to_numpy()

data_high = data.copy()
data_high["PV"] = df["pv_high"].to_numpy()

schedule_low, cost_low = optimise_hems(data_low)
schedule_high, cost_high = optimise_hems(data_high)

# Calculate comparison indicators
def calculate_metrics(schedule, total_cost):

    return {
        "PV available (kWh)": schedule["PV"].sum(),
        "PV used (kWh)": schedule["PV used"].sum(),
        "PV curtailed (kWh)": schedule["PV curtailed"].sum(),
        "Battery charged (kWh)": schedule["Battery charge"].sum(),
        "Battery discharged (kWh)": schedule["Battery discharge"].sum(),
        "Grid import (kWh)": schedule["Grid import"].sum(),
        "Grid export (kWh)": schedule["Grid export"].sum(),
        "Total cost": total_cost
    }


comparison = pd.DataFrame({
    "PV low": calculate_metrics(schedule_low, cost_low),
    "PV high": calculate_metrics(schedule_high, cost_high)
})

print("\n===== PV LOW vs PV HIGH COMPARISON =====")
print(comparison.round(3))

hours = np.arange(N)

fig, axes = plt.subplots(
    4, 1,
    figsize=(13, 14),
    sharex=True
)

# Available and used PV
axes[0].plot(
    hours, schedule_low["PV"],
    label="PV available - Low"
)

axes[0].plot(
    hours, schedule_high["PV"],
    label="PV available - High"
)

axes[0].plot(
    hours, schedule_low["PV used"],
    "--",
    label="PV used - Low"
)

axes[0].plot(
    hours, schedule_high["PV used"],
    "--",
    label="PV used - High"
)

axes[0].set_ylabel("Power (kW)")
axes[0].set_title("Comparison of PV generation")
axes[0].legend()
axes[0].grid(True)


# Battery charging
axes[1].plot(
    hours, schedule_low["Battery charge"],
    label="Charging - PV low"
)

axes[1].plot(
    hours, schedule_high["Battery charge"],
    label="Charging - PV high"
)

axes[1].set_ylabel("Power (kW)")
axes[1].set_title("Battery charging behaviour")
axes[1].legend()
axes[1].grid(True)


# Battery discharging
axes[2].plot(
    hours, schedule_low["Battery discharge"],
    label="Discharging - PV low"
)

axes[2].plot(
    hours, schedule_high["Battery discharge"],
    label="Discharging - PV high"
)

axes[2].set_ylabel("Power (kW)")
axes[2].set_title("Battery discharging behaviour")
axes[2].legend()
axes[2].grid(True)


# Battery state of charge
soc_low = (
    [SOC_INITIAL] +
    schedule_low["SoC end"].tolist()
)

soc_high = (
    [SOC_INITIAL] +
    schedule_high["SoC end"].tolist()
)

axes[3].plot(
    np.arange(N + 1),
    soc_low,
    marker="o",
    label="SoC - PV low"
)

axes[3].plot(
    np.arange(N + 1),
    soc_high,
    marker="o",
    label="SoC - PV high"
)

axes[3].axhline(
    SOC_MIN,
    linestyle=":",
    label="Minimum SoC"
)

axes[3].axhline(
    SOC_MAX,
    linestyle=":",
    label="Maximum SoC"
)

axes[3].set_ylabel("Energy (kWh)")
axes[3].set_xlabel("Hour")
axes[3].set_title("Battery state of charge comparison")
axes[3].legend()
axes[3].grid(True)

axes[3].set_xticks(np.arange(0, N + 1, 2))

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))

plt.plot(
    hours, schedule_low["Grid import"],
    label="Grid import - PV low"
)

plt.plot(
    hours, schedule_high["Grid import"],
    label="Grid import - PV high"
)

plt.plot(
    hours, schedule_low["Grid export"],
    "--",
    label="Grid export - PV low"
)

plt.plot(
    hours, schedule_high["Grid export"],
    "--",
    label="Grid export - PV high"
)

plt.xlabel("Hour")
plt.ylabel("Power (kW)")
plt.title("Grid import and export: PV low vs PV high")
plt.xticks(np.arange(0, N, 2))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#====================
#   Exercise 3
#====================

# Case 1: Optimisation using forecast demand
data_forecast = data.copy()

schedule_forecast, forecast_optimised_cost = optimise_hems(
    data_forecast
)

# Case 2: Optimisation using actual demand (perfect forecast)
data_actual = data.copy()
data_actual["Demand"] = df["Demand"].to_numpy()

schedule_actual, perfect_cost = optimise_hems(
    data_actual
)

actual_demand = df["Demand"].to_numpy()

forecast_pv_used = schedule_forecast["PV used"].to_numpy()
forecast_charge = schedule_forecast["Battery charge"].to_numpy()
forecast_discharge = schedule_forecast["Battery discharge"].to_numpy()

# Calculate grid power needed with actual demand
net_grid_actual = (
    actual_demand
    - forecast_pv_used
    - forecast_discharge
    + forecast_charge
)

realised_import = np.maximum(net_grid_actual, 0)
realised_export = np.minimum(
    np.maximum(-net_grid_actual, 0),
    GRID_POWER_MAX
)

additional_curtailment = np.maximum(
    np.maximum(-net_grid_actual, 0) - GRID_POWER_MAX,
    0
)

if np.any(realised_import > GRID_POWER_MAX + 1e-6):
    raise ValueError(
        "Actual demand exceeds the grid import limit "
        "under the forecast-based battery schedule. "
        "The schedule cannot be followed without adjustment."
    )

realised_forecast_cost = np.sum(
    data["Price"].to_numpy()
    * (
        realised_import
        - SELL_FRACTION * realised_export
    )
    * DT
)

print(
    "Additional PV curtailment:",
    additional_curtailment.sum(),
    "kWh"
)

# Cost of forecast error

forecast_error_cost = realised_forecast_cost - perfect_cost

print("\n========== EXERCISE 3 RESULTS ==========")

print(
    f"Optimised cost using forecast demand: "
    f"{forecast_optimised_cost:.4f}"
)

print(
    f"Actual cost when following forecast schedule: "
    f"{realised_forecast_cost:.4f}"
)

print(
    f"Optimised cost using perfect demand forecast: "
    f"{perfect_cost:.4f}"
)

print("----------------------------------------")

print(
    f"Cost of demand forecast error: "
    f"{forecast_error_cost:.4f}"
)

if forecast_error_cost > 0:
    print(
        "The demand forecasting error increases "
        "the household electricity cost."
    )
elif forecast_error_cost < 0:
    print(
        "The forecast-based schedule has a lower calculated "
        "cost in this comparison. Check the assumptions "
        "and constraints before interpreting this result."
    )
else:
    print("The forecast error has no calculated cost impact.")

# Create comparison table

results_comparison = pd.DataFrame({
    "Scenario": [
        "Forecast demand - optimised objective",
        "Forecast schedule - actual realised cost",
        "Actual demand - perfect forecast"
    ],
    "Cost": [
        forecast_optimised_cost,
        realised_forecast_cost,
        perfect_cost
    ]
})

print("\nCost comparison:")
print(results_comparison.to_string(index=False))

results_comparison.to_csv(
    "demand_forecast_cost_comparison.csv",
    index=False
)


#====================
#   Exercise 4
#====================

from scipy.optimize import linprog

# Actual demand for two hours
actual_demand = np.array([1.0, 1.0])

forecast_A = np.array([1.1, 0.1])
forecast_B = np.array([0.0, 1.0])
prices = np.array([1.0, 10.0])

battery_energy = 1.0

# Calculate RMSE
rmse_A = np.sqrt(np.mean((actual_demand - forecast_A)**2))
rmse_B = np.sqrt(np.mean((actual_demand - forecast_B)**2))

def optimise_battery(forecast):
    result = linprog(
        c=-prices,
        A_eq=[[1, 1]],
        b_eq=[battery_energy],
        bounds=[
            (0, forecast[0]),
            (0, forecast[1])
        ],
        method="highs"
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x


# Optimal battery schedules
discharge_A = optimise_battery(forecast_A)
discharge_B = optimise_battery(forecast_B)

import_A = np.maximum(actual_demand - discharge_A, 0)
import_B = np.maximum(actual_demand - discharge_B, 0)

# Actual electricity costs
cost_A = np.sum(import_A * prices)
cost_B = np.sum(import_B * prices)

# Results
results = pd.DataFrame({
    "Hour": [1, 2],
    "Actual demand": actual_demand,
    "Forecast A": forecast_A,
    "Forecast B": forecast_B,
    "Battery discharge A": discharge_A,
    "Battery discharge B": discharge_B,
    "Electricity price": prices,
    "Grid import A": import_A,
    "Grid import B": import_B
})

print("\n===== COUNTEREXAMPLE RESULTS =====")
print(results.round(3).to_string(index=False))

print("\n===== RMSE COMPARISON =====")
print(f"Forecast A RMSE: {rmse_A:.4f} kWh")
print(f"Forecast B RMSE: {rmse_B:.4f} kWh")

print("\n===== ACTUAL ELECTRICITY COST =====")
print(f"Cost using Forecast A: {cost_A:.2f} EUR")
print(f"Cost using Forecast B: {cost_B:.2f} EUR")

print("\n===== CONCLUSION =====")

if rmse_A < rmse_B and cost_A > cost_B:
    print("Forecast A has lower RMSE but produces a worse decision.")
    print(f"Additional cost: {cost_A - cost_B:.2f} EUR")

