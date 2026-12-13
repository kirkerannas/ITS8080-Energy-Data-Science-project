#=========================
#   1. Data dictionary
#=========================

import pandas as pd
import numpy as np

# Read your dataset
df = pd.read_csv("261972_training.csv")

# Create an empty list
data = []

# Describe every variable
for col in df.columns:
    x = df[col]
    name = col.lower()

    # Assign units
    if name == "timestamp":
        unit = "Date and time"
        resolution = "1 hour"

    elif name == "demand":
        unit = "kW"
        resolution = "1 hour"

    elif name == "price":
        unit = "Euro/kWh"
        resolution = "1 hour"

    elif name.startswith("pv_mod") or name == "pv":
        unit = "kW"
        resolution = "1 hour"

    elif "shortwave_radiation" in name:
        unit = "W/m²"
        resolution = "1 hour"

    elif "direct_normal_irradiance" in name:
        unit = "W/m²"
        resolution = "1 hour"

    elif "direct_radiation" in name or "diffuse_radiation" in name:
        unit = "W/m²"
        resolution = "1 hour"

    elif "temperature" in name:
        unit = "°C"
        resolution = "1 hour"

    elif "humidity" in name or "cloud_cover" in name:
        unit = "%"
        resolution = "1 hour"

    elif "pressure" in name:
        unit = "hPa"
        resolution = "1 hour"

    elif "wind_speed" in name:
        unit = "km/h"
        resolution = "1 hour"

    else:
        unit = "Not specified"
        resolution = "1 hour"

    # Calculate statistics for numeric variables
    if pd.api.types.is_numeric_dtype(x):
        minimum = x.min()
        maximum = x.max()
        mean = x.mean()
    else:
        minimum = x.min()
        maximum = x.max()
        mean = np.nan

    # Add variable information
    data.append({
        "Variable": col,
        "Unit": unit,
        "Sampling resolution": resolution,
        "Minimum": minimum,
        "Maximum": maximum,
        "Mean": mean,
        "Missing values": x.isna().sum()
    })

# Convert the list into a DataFrame
dictionary = pd.DataFrame(data)


# Display the result
print(dictionary)



#====================
#   2.Visulising PV
#====================



import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 1. Load the dataset
df = pd.read_csv("261972_training.csv")

# 2. Convert timestamps to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

# 3. Select the first two days (48 hours)
start_time = df["timestamp"].min()
end_time = start_time + pd.Timedelta(days=2)

data = df[
    (df["timestamp"] >= start_time) &
    (df["timestamp"] < end_time)
].copy()

# 4. Extract variables
timestamps = data["timestamp"]
demand = data["Demand"].to_numpy(dtype=float)
pv_generation = data["pv"].to_numpy(dtype=float)
electricity_price = data["Price"].to_numpy(dtype=float)

# 5. Display selected period
print("Number of observations:", len(data))
print("Start time:", timestamps.min())
print("End time:", timestamps.max())


# Common function for formatting the time axis
def format_time_axis(ax):
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d %b %H:%M", tz=timestamps.dt.tz)
    )
    ax.set_xlim(start_time, end_time)
    ax.set_xlabel("Date and time")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()


# 6. Graph 1: Electricity demand
plt.figure(figsize=(12, 5))
ax = plt.gca()

ax.plot(timestamps, demand, marker="o", markersize=3,
        label="Electricity demand")

ax.set_title("Electricity demand for two days")
ax.set_xlabel("Date and time")
ax.set_ylabel("Electricity demand (kW)")
ax.legend()

format_time_axis(ax)
plt.show()


# 7. Graph 2: PV generation
plt.figure(figsize=(12, 5))
ax = plt.gca()

ax.plot(timestamps, pv_generation, marker="o", markersize=3,
        label="PV generation")

ax.set_title("Solar PV generation for two days")
ax.set_xlabel("Date and time")
ax.set_ylabel("PV generation (kW)")
ax.legend()

format_time_axis(ax)
plt.show()


# 8. Graph 3: Electricity price
plt.figure(figsize=(12, 5))
ax = plt.gca()

ax.plot(timestamps, electricity_price, marker="o", markersize=3,
        label="Electricity price")

ax.set_title("Electricity price for two days")
ax.set_xlabel("Date and time")
ax.set_ylabel("Electricity price (Euro/kWh)")
ax.legend()

format_time_axis(ax)
plt.show()
