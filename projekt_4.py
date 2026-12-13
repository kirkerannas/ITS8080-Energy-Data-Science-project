#===========
#Ülesanne 1
#===========

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Load the dataset
df = pd.read_csv("261972_training.csv")

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df = df.sort_values("timestamp")

# Variables and units
variables = {
    "Demand": ("Demand", "Demand (kW)"),
    "Price": ("Price", "Price (Euro/kWh)"),
    "PV generation": ("pv", "PV generation (kW)")
}

# Create single continuous time-series plots spanning all months
for title, (column, unit) in variables.items():
    fig, ax = plt.subplots(figsize=(14, 4))

    # Hourly observations across the entire dataset
    ax.plot(
        df["timestamp"],
        df[column],
        linewidth=0.5,
        alpha=0.5,
        label="Hourly values"
    )

    ax.set_title(f"{title} over time")
    ax.set_xlabel("Date")
    ax.set_ylabel(unit)
    
    # Configure x-axis to display ticks for every month
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()
    plt.show()

# Statistical summaries
columns = ["Demand", "Price", "pv"]

summary = df[columns].describe().T
summary["missing"] = df[columns].isna().sum()
summary = summary.rename(
    columns={"50%": "median"}
)

# Add variable names with units
summary.index = [
    "Demand (kW)",
    "Price (Euro/kWh)",
    "PV Generation (kW)"
]

print(summary.round(3))


#===========
#Ülesanne 2
#===========

# 1st plot: Daily average of demand and PV (kW)
df["date"] = df["timestamp"].dt.date
daily = df.groupby("date")[["Demand", "pv"]].mean().reset_index()
daily = daily.rename(columns={"pv": "PV generation"})

fig, ax = plt.subplots(figsize=(14, 4))

for col in daily.columns.drop("date"):
    ax.plot(daily["date"], daily[col], linewidth=1, label=col)

ax.set_title("Yearly demand vs. PV generation (daily average)")
ax.set_xlabel("Date")
ax.set_ylabel("Demand (kW)")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.legend(title="Series", bbox_to_anchor=(1.02, 1), loc="upper left")

fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("demand_vs_pv.png", dpi=150, bbox_inches="tight")
plt.show()

#2nd plot: temperature vs demand

import seaborn as sns


# Daily averages from the hourly data

ee = df.groupby("date")[["Demand", "Temperature"]].mean().reset_index()
ee = ee.rename(columns={"Demand": "demand_kw", "Temperature": "temperature_c"})
ee["date"] = pd.to_datetime(ee["date"])

ee = ee.copy()
ee["month"] = ee["date"].dt.month
ee["season"] = pd.cut(
    ee["month"],
    bins=[0, 2, 5, 8, 11, 12],
    labels=["Winter", "Spring", "Summer", "Autumn", "Winter2"],
    include_lowest=True
)
ee["season"] = ee["season"].replace({"Winter2": "Winter"})
ee["season"] = ee["season"].cat.remove_unused_categories()

fig, ax = plt.subplots(figsize=(7, 5))
sns.scatterplot(
    data=ee,
    x="temperature_c",
    y="demand_kw",
    hue="season",
    alpha=0.7,
    ax=ax
)
ax.set_title("Demand vs temperature")
ax.set_xlabel("Outdoor temperature (°C)")
ax.set_ylabel("Daily average demand (kW)")
plt.savefig("demand_vs_temperature.png", dpi=150, bbox_inches="tight")
plt.show()

#==============
#  Ülesanne 4
#==============

#1
# Daily average pressure (hPa)
df["date"] = df["timestamp"].dt.date
daily = df.groupby("date")[["Pressure (hPa)"]].mean().reset_index()
daily = daily.rename(columns={"Pressure (hPa)": "Pressure"})
daily["date"] = pd.to_datetime(daily["date"])

fig, ax = plt.subplots(figsize=(10, 5))

for col in daily.columns.drop("date"):
    ax.plot(daily["date"], daily[col], linewidth=1, label=col)

ax.set_title("Annual air pressure")
ax.set_xlabel("Date")
ax.set_ylabel("Pressure (hPa)")
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("pressure.png", dpi=150, bbox_inches="tight")
plt.show()

#2
# Daily average pressure (hPa)

fig, ax = plt.subplots(figsize=(10, 5))

for col in daily.columns.drop("date"):
    ax.plot(daily["date"], daily[col], linewidth=1, label=col)

ax.set_title("Annual air pressure")
ax.set_xlabel("Date")
ax.set_ylabel("Pressure (hPa)")
ax.set_ylim(bottom=0)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

fig.autofmt_xdate()
plt.tight_layout()
plt.savefig("pressure.png", dpi=150, bbox_inches="tight")
plt.show()
