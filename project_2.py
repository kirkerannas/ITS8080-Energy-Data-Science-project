#================================
#      Exercise 1
#================================
import pandas as pd
import plotly.subplots as sp
import plotly.graph_objects as go
from statsmodels.tsa.seasonal import seasonal_decompose

demand = pd.read_csv("261972_training.csv")
demand["timestamp"] = pd.to_datetime(
    demand["timestamp"], utc=True
)
demand = demand.set_index("timestamp").sort_index()
demand = demand[~demand.index.duplicated(keep="first")]
demand = demand.asfreq("h")
demand["Demand"] = demand["Demand"].interpolate(method="time")

# Additive decomposition with period = 24
daily_decomposition = seasonal_decompose(
    demand["Demand"],
    model="additive",
    period=24
)

fig = sp.make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Observed Demand",
        "Trend",
        "Seasonality",
        "Remainder"
    ],
    vertical_spacing=0.06
)

# Demand
fig.add_trace(
    go.Scatter(
        x=demand.index,
        y=daily_decomposition.observed,
        name="Observed"
    ),
    row=1, col=1
)

# Trend
fig.add_trace(
    go.Scatter(
        x=demand.index,
        y=daily_decomposition.trend,
        name="Trend"
    ),
    row=2, col=1
)

# Seasonal component
fig.add_trace(
    go.Scatter(
        x=demand.index,
        y=daily_decomposition.seasonal,
        name="Seasonal"
    ),
    row=3, col=1
)

# Residual component
fig.add_trace(
    go.Scatter(
        x=demand.index,
        y=daily_decomposition.resid,
        name="Residual"
    ),
    row=4, col=1
)

fig.update_yaxes(title_text="Demand (kW)", row=1, col=1)
fig.update_yaxes(title_text="kW", row=2, col=1)
fig.update_yaxes(title_text="kW", row=3, col=1)
fig.update_yaxes(title_text="kW", row=4, col=1)
fig.update_layout(
    title="Additive decomposition with period = 24",
    height=850,
    showlegend=False
)

fig.update_xaxes(title_text="Time", row=4, col=1)

fig.show()


#===================
#   Exercise 3
#===================

import matplotlib.pyplot as plt
average_day = demand.groupby(
    demand.index.hour
)["Demand"].mean()

# Typical daily profile
average_day.plot(
    title="Average daily demand profile",
    xlabel="Hour of day",
    ylabel="Demand [kW]",
    marker="o",
    figsize=(10, 5),
    grid=True
)

plt.xticks(range(24))
plt.tight_layout()
plt.show()


demand["hour"] = demand.index.hour
demand["day_type"] = demand.index.dayofweek.map(
    lambda day: "Weekday" if day < 5 else "Weekend"
)
profiles = demand.groupby(
    ["day_type", "hour"]
)["Demand"].mean().unstack(level=0)

# Plot weekday and weekend profiles
profiles.plot(
    title="Average demand: weekday vs. weekend",
    xlabel="Hour of day",
    ylabel="Demand [kW]",
    marker="o",
    figsize=(10, 5),
    grid=True
)

plt.xticks(range(24))
plt.legend(title="Day type")
plt.tight_layout()
plt.show()


