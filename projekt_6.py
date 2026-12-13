#==========================
#     Exercise 1
#==========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# Visualization settings
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)

df = pd.read_csv("261972_training.csv")

# Timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

# Sorting by date
df = df.sort_values("timestamp")

correlation = df.select_dtypes(
    include=np.number
).corr()



#Graph 1. Demand and temperature

# Calculate daily averages
daily_data = (
    df.set_index("timestamp")
      [["Demand", "Temperature"]]
      .resample("D")
      .mean()
)

fig, ax1 = plt.subplots(figsize=(12, 5))

ax1.xaxis.set_major_formatter(
    mdates.DateFormatter("%b %Y")
)

ax1.xaxis.set_major_locator(
    mdates.MonthLocator(interval=1)
)

plt.xticks(rotation=45)

# Electricity demand
ax1.plot(
    daily_data.index,
    daily_data["Demand"],
    label="Demand (kW)",
    color="orange",
    linewidth=1
)

ax1.set_xlabel("Date")
ax1.set_ylabel("Demand (kW)")
ax1.set_title("Monthly electricity demand and temperature")

# Temperature
ax2 = ax1.twinx()
ax2.plot(
    daily_data.index,
    daily_data["Temperature"],
    label="Temperature",
    color="teal",
    linewidth=1
)

ax2.set_ylabel("Temperature (°C)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="upper right",
    bbox_to_anchor=(1, 1.15)
)

plt.tight_layout()
plt.show()


# Graph 2. Demand and weather contitions

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Temperature",
    y="Demand",
    hue="Cloud_cover (%)",
    palette="viridis",
    alpha=0.6
)

plt.title(
    "Electricity demand vs temperature and cloud cover"
)

plt.xlabel("Temperature (°C)")
plt.ylabel("Demand (kW)")

plt.legend(
    title="Cloud cover (%)",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.tight_layout()
plt.show()


#making stastics
#Demand statistics

print("\n Electricity demand statistics")

demand = df["Demand"]

print("Mean:", round(demand.mean(), 3))
print("Median:", round(demand.median(), 3))
print("Standard deviation:", round(demand.std(), 3))
print("Variance:", round(demand.var(), 3))
print("Minimum:", round(demand.min(), 3))
print("Maximum:", round(demand.max(), 3))
print("Range:", round(demand.max() - demand.min(), 3))
print("Skewness:", round(demand.skew(), 3))


#Weather statistics
weather_variables = [
    "Temperature",
    "Wind_speed_10m (km/h)",
    "Cloud_cover (%)"
]

print("\n Weather statistics")

print(
    df[weather_variables]
    .describe()
    .round(3)
)

variables = [
    "Price",
    "pv",
    "pv_mod1",
    "pv_mod2",
    "pv_mod3",
]

#Price statistics

print("\n Electricity price")
print(df["Price"].describe().round(3))

#PV statistics
pv_variables = [
    "pv",
    "pv_mod1",
    "pv_mod2",
    "pv_mod3"
]

print("\n PV generation statistics")
print(df[pv_variables].describe().round(3))



#==========================
#     Exercise 2
#==========================
from io import BytesIO
from IPython.display import Image, display
from scipy.stats import yeojohnson

try:
    import ipywidgets as widgets
    WIDGETS_AVAILABLE = True
except ImportError:
    WIDGETS_AVAILABLE = False

numeric_cols = df.select_dtypes(include=np.number).columns

# Identifying variables requiring transformation
skewness_before = df[numeric_cols].skew()

columns_to_transform = skewness_before[
    skewness_before.abs() > 1
].index.tolist()

print("Variables requiring transformation:")
print(columns_to_transform)


# Applying Yeo-Johnson transformation
df_transformed = df.copy()

lambdas = {}

for col in columns_to_transform:
    valid = df[col].notna()

    transformed_values, lam = yeojohnson(
        df.loc[valid, col].values
    )

    df_transformed.loc[valid, col + "_yj"] = transformed_values

    lambdas[col] = lam


# Comparing skewness before and after
comparison = pd.DataFrame({
    "Original skewness": skewness_before[columns_to_transform],
    "Transformed skewness": [
        df_transformed[col + "_yj"].skew()
        for col in columns_to_transform
    ]
})

print("\nSkewness comparison:")
display(comparison.round(3))


# displaying distributions
def show_transform(column, kind="raw"):

    if kind == "raw":
        x = df[column].dropna()
        label = "Original"

    else:
        x = df_transformed[column + "_yj"].dropna()
        label = "Yeo-Johnson"

    skewness = x.skew()

    fig, ax = plt.subplots(figsize=(15, 7))

    ax.hist(x, bins=40, edgecolor="black")

    ax.set_title(
        f"{column} | {label} | Skewness = {skewness:.2f}"
    )

    ax.set_xlabel("Value")
    ax.set_ylabel("Count")

    plt.tight_layout()

    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)

    png_data = buffer.getvalue()
    buffer.close()

    return png_data

if WIDGETS_AVAILABLE:

    variable_selector = widgets.Dropdown(
        options=columns_to_transform,
        value=columns_to_transform[0],
        description="Variable:"
    )

    transform_selector = widgets.Dropdown(
        options=["raw", "yeo-johnson"],
        value="raw",
        description="Transform:"
    )
    transform_image = widgets.Image(
        value=show_transform(
            columns_to_transform[0], "raw"
        ),
        format="png"
    )

    def update_transform(change):

        transform_image.value = show_transform(
            variable_selector.value,
            transform_selector.value
        )

    variable_selector.observe(
        update_transform, names="value"
    )

    transform_selector.observe(
        update_transform, names="value"
    )

    display(widgets.VBox([
        variable_selector,
        transform_selector,
        transform_image
    ]))

else:
    display(
        Image(data=show_transform(
            columns_to_transform[0], "raw"
        ))
    )


#==========================
#     Exercise 3
#==========================
from sklearn.feature_selection import mutual_info_regression


#Creating features
df["lag1"] = df["Demand"].shift(1)

df["hour"] = df["timestamp"].dt.hour

df["temperature"] = df["Temperature"]

candidate_features = [
    "lag1",
    "hour",
    "temperature"
]

fs_df = df[candidate_features + ["Demand"]].dropna().copy()

X_fs = fs_df[candidate_features]
y_fs = fs_df["Demand"]

# Mutual Information
mi = mutual_info_regression(
    X_fs,
    y_fs,
    random_state=42
)

mi_scores = pd.Series(
    mi,
    index=candidate_features
).sort_values(ascending=False)

# Displaying feature importance
TOP_K = 3

display(
    mi_scores.head(TOP_K).to_frame("MI score").round(4)
)
mi_scores.head(TOP_K).sort_values().plot(
    kind="barh",
    figsize=(7, 4),
    title="Mutual Information"
)

plt.xlabel("MI score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()



#==========================
#     Exercise 4
#==========================

# Feature availability and lead times

feature_availability = pd.DataFrame({
    "Feature": ["lag1", "hour", "temperature"],
    "Lead time": ["1 hour", "Known in advance", "0 hours"],
    "Available before prediction": [True, True, False]
})

print("Feature availability:")
display(feature_availability)


# Removing unavailable features from modelling set

# (Temperature is excluded because actual temperature
#  at the prediction hour is not known in advance.)

candidate_features = [
    "lag1",
    "hour"
]

# Prepare modelling dataset
fs_df = df[candidate_features + ["Demand"]].dropna().copy()

X_fs = fs_df[candidate_features]
y_fs = fs_df["Demand"]

#==========================
#     Exercise 5
#==========================

# Mutual Information without temperature

mi = mutual_info_regression(
    X_fs,
    y_fs,
    random_state=42
)

mi_scores = pd.Series(
    mi,
    index=candidate_features
).sort_values(ascending=False)

print("\nMutual Information scores:")
display(mi_scores.to_frame("MI score").round(4))

# Ploting feature importance
mi_scores.sort_values().plot(
    kind="barh",
    figsize=(7, 4),
    title="Mutual Information and features"
)

plt.xlabel("MI score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()
