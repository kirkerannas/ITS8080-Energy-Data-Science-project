#=========================
#      Exercise 1
#=========================
#          A)
#=========================

import pandas as pd
import numpy as np

# 1. Load the provided CSV dataset
file_path = r"261972_training.csv"

df = pd.read_csv(file_path)

# 2. Convert timestamp to datetime and set it as the index
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
df["timestamp"] = df["timestamp"].dt.tz_convert("Europe/Tallinn")
df = df.set_index("timestamp").sort_index()

# 3. Select the three PV module variables
pv_cols = ["pv_mod1", "pv_mod2", "pv_mod3"]

# 4. Check missing values
missing_summary = pd.DataFrame({
    "missing_count": df[pv_cols].isna().sum(),
    "missing_percent": (100 * df[pv_cols].isna().mean()).round(2)
})

print("\nMissing values summary:")
print(missing_summary)

print("\nNot a Number (NaN) values currently visible:")
print(df[pv_cols].isna().sum().to_frame("NaN count"))

# 5. Check negative values
print("\nNegative values in PV variables:")
print((df[pv_cols] < 0).sum())

# 6. Check duplicate timestamps
print("\nDuplicate timestamps:", df.index.duplicated().sum())

# 7. Identify missing hourly timestamps
expected_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h"
)

missing_timestamps = expected_index.difference(df.index)

print("\nMissing timestamps:", len(missing_timestamps))
print(missing_timestamps)

# 8. Identify potential outliers using the IQR method
print("\nPotential outliers (IQR method):")

for col in pv_cols:
    values = df[col].dropna()

    Q1 = values.quantile(0.25)
    Q3 = values.quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = values[
        (values < lower_bound) | (values > upper_bound)
    ]

    print(
        f"{col}: {len(outliers)} potential outliers "
        f"({100 * len(outliers) / len(values):.2f}%)"
    )

# 9. Check whether PV modules contain identical values
complete_pv = df[pv_cols].dropna()

print("\nCorrelation between PV variables:")
print(df[pv_cols].corr())

print(
    "\nRows where all three PV values are identical:",
    complete_pv.nunique(axis=1).eq(1).sum()
)

#=========================
#          B)
#=========================

import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Load
# ------------------------------------------------------------------
PATH = "261972_training.csv"      # put the CSV next to this script, or give the full path
df = pd.read_csv(PATH, parse_dates=["timestamp"]).set_index("timestamp")
df["irr"] = df["direct_radiation (W/m²)"] + df["diffuse_radiation (W/m²)"]
df["hour"], df["month"] = df.index.hour, df.index.month
df["date"] = df.index.tz_localize(None).normalize()
t = df.index.tz_localize(None)                       # naive timestamps for plotting

cols = ["pv_mod1", "pv_mod2", "pv_mod3"]
colors = {"pv_mod1": "#1f77b4", "pv_mod2": "#d62728", "pv_mod3": "#2ca02c"}
miss = df[cols].isna()
day = df["irr"] > 0

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(name, dpi=130)
    plt.show()

# ------------------------------------------------------------------
# Fig 1. Hours missing per month
# ------------------------------------------------------------------
monthly = miss.groupby(t.to_period("M")).mean() * 100
monthly.index = monthly.index.strftime("%Y-%m")

fig, ax = plt.subplots(figsize=(12, 4.5))
monthly.plot(kind="bar", ax=ax, color=[colors[c] for c in cols], width=0.8)
ax.set_ylabel("Missing (%)")
ax.set_xlabel("")
ax.set_title("Share of hours missing per month")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Fig 2. Missing rate by hour of day (with mean irradiance for context)
# ------------------------------------------------------------------
df["hour"] = df.index.hour + 1
hours = range(1, 25)
fig, ax = plt.subplots(figsize=(10, 4.5))
for c in cols:
    ax.plot(hours, miss[c].groupby(df["hour"]).mean() * 100, marker="o", color=colors[c], label=c)
ax.set_xlabel("Hour of day")
ax.set_ylabel("Missing (%)")
ax.set_xticks(range(1, 25))
ax2 = ax.twinx()
ax2.fill_between(hours, df.groupby("hour")["irr"].mean(), color="gold", alpha=0.25)
ax2.set_ylabel("Mean irradiance (W/m²)")
ax.set_zorder(ax2.get_zorder() + 1)             
ax.patch.set_visible(False)
ax.set_title("Missing rate by hour of day")
ax.legend(loc="upper left")
fig.tight_layout()
plt.show()

# ------------------------------------------------------------------
# Fig 3. Same test inside irradiance deciles (removes the weather effect)
# ------------------------------------------------------------------

df["irr_dec"] = pd.qcut(df["irr"], 10, labels=False, duplicates="drop") + 1
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
w = 0.38
for ax, c in zip(axes, cols):
    na = df[c].isna()
    m_ = df.loc[na].groupby("irr_dec")["pv"].mean()
    o_ = df.loc[~na].groupby("irr_dec")["pv"].mean()
    x = np.arange(1, 11)
    ax.bar(x - w / 2, o_.reindex(x), w, color="lightgray", label="observed rows")
    ax.bar(x + w / 2, m_.reindex(x), w, color=colors[c], label="missing rows")
    ax.set_title(c); ax.set_xlabel("Irradiance decile")
axes[0].set_ylabel("Mean true PV"); axes[0].legend()
fig.suptitle("True PV in missing vs observed rows, within irradiance deciles")
plt.show()

# ------------------------------------------------------------------
# Fig 4. pv_mod3: daily number of missing hours vs daily mean temperature
# ------------------------------------------------------------------
daily = df.groupby("date").agg(miss3=("pv_mod3", lambda s: s.isna().sum()), temp=("Temperature", "mean"))
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.bar(daily.index, daily["miss3"], color=colors["pv_mod3"], width=1.0, label="pv_mod3 missing hours per day")
ax.set_ylabel("Missing hours per day")
ax2 = ax.twinx()
ax2.plot(daily.index, daily["temp"], color="black", lw=0.9, label="daily mean temperature")
ax2.set_ylabel("Temperature (°C)")
ax.set_title("PV mod3 gaps vs temperature")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center")
plt.show()

#=========================
#          C)
#=========================

target = "pv_mod1"

# Preserve the cleaned original dataset
df_original = df.copy()

print("Original dataset shape:", df_original.shape)
print("Missing pv_mod1 values:", df_original[target].isna().sum())
print(
    "Missing percentage:",
    round(df_original[target].isna().mean() * 100, 2), "%"
)


# ---------------------------------------------------
# Method 1: Deletion
# ---------------------------------------------------

df_deletion = df_original.dropna(subset=[target]).copy()

print("\nMETHOD 1: DELETION")
print("Original rows:", len(df_original))
print("Rows after deletion:", len(df_deletion))
print("Rows deleted:", len(df_original) - len(df_deletion))
print("Remaining missing values:", df_deletion[target].isna().sum())


# ------------------------------------------------------------
# Method 2: Univariate
# ------------------------------------------------------------

df_median = df_original.copy()

pv_median = df_median[target].median()

df_median[target] = df_median[target].fillna(pv_median)

print("\nMETHOD 2: MEDIAN IMPUTATION")
print("Median used:", pv_median)
print("Missing values before:", df_original[target].isna().sum())
print("Missing values after:", df_median[target].isna().sum())


# ------------------------------------------------------------
# Method 3: Multivariate imputation
# ------------------------------------------------------------

df_knn = df_original.copy()

candidate_predictors = [
    "pv_mod2",
    "pv_mod3",
    "Demand",
    "Price",
    "Temperature",
    "Pressure (hPa)",
    "Cloud_cover (%)",
    "Cloud_cover_low (%)",
    "Cloud_cover_mid (%)",
    "Cloud_cover_high (%)",
    "Wind_speed_10m (km/h)",
    "direct_radiation (W/m²)",
    "diffuse_radiation (W/m²)",
    "direct_normal_irradiance (W/m²)",
    "irr",
    "hour",
    "month"
]

predictors = [
    col for col in candidate_predictors
    if col in df_knn.columns
    and col != target
    and pd.api.types.is_numeric_dtype(df_knn[col])
]

if not predictors:
    raise ValueError("No numeric predictor variables were found.")

knn_data = df_knn[[target] + predictors].copy()

knn_data = knn_data.apply(
    pd.to_numeric,
    errors="coerce"
)

missing_mask = knn_data[target].isna()

X = knn_data[predictors].copy()

X = X.fillna(X.median())

X = X.dropna(axis=1, how="all")
X = X.loc[:, X.nunique(dropna=True) > 1]

if X.shape[1] == 0:
    raise ValueError("No usable predictor variables remain.")


# Manual standardisation
# ------------------------------------------------------------

means = X.mean()
stds = X.std().replace(0, 1)

X_scaled = (X - means) / stds

observed_mask = ~missing_mask

reference_X = X_scaled.loc[observed_mask]
reference_y = knn_data.loc[observed_mask, target]


# Find the five nearest neighbours for each missing row
# ------------------------------------------------------------

k = 5

for row_index in knn_data.index[missing_mask]:

    target_row = X_scaled.loc[row_index].to_numpy(dtype=float)

    distances = np.sqrt(
        ((reference_X.to_numpy() - target_row) ** 2).sum(axis=1)
    )

    nearest_positions = np.argsort(distances)[:k]

    nearest_distances = distances[nearest_positions]

    nearest_values = reference_y.iloc[nearest_positions].to_numpy()

    if np.any(nearest_distances == 0):

        estimate = nearest_values[nearest_distances == 0].mean()

    else:

        weights = 1 / nearest_distances

        estimate = np.sum(weights * nearest_values) / np.sum(weights)

    df_knn.loc[row_index, target] = estimate


print("\nMETHOD 3: MANUAL KNN IMPUTATION")
print("Number of neighbours:", k)
print("Method: distance-weighted average")
print("Missing values before:", missing_mask.sum())
print("Missing values after:", df_knn[target].isna().sum())

#=========================
#      Exercise 2
#=========================

# Compare imputation methods: Numerical summary

comparison = {
    "Observed values": df_original[target].dropna(),
    "Deletion": df_deletion[target],
    "Median imputation": df_median[target],
    "KNN imputation": df_knn[target]
}

summary_table = pd.DataFrame({
    name: {
        "Count": values.count(),
        "Missing values": values.isna().sum(),
        "Mean": values.mean(),
        "Variance": values.var(),
        "Standard deviation": values.std(),
        "Median": values.median(),
        "Minimum": values.min(),
        "Maximum": values.max()
    }
    for name, values in comparison.items()
}).T


#=========================
#          A)
#=========================

summary_table = summary_table.round(3)

print("\nNUMERICAL COMPARISON OF IMPUTATION METHODS")
print("=" * 75)
print(summary_table.to_string())

# Display table as a separate figure
fig, ax = plt.subplots(figsize=(15, 2.5))

ax.axis("off")

table = ax.table(
    cellText=summary_table.values,
    rowLabels=summary_table.index,
    colLabels=summary_table.columns,
    cellLoc="center",
    rowLoc="center",
    loc="center"
)

# Format table
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.15, 1.8)

# Style header
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight="bold")
        cell.set_facecolor("#D9EAF7")
    elif col == -1:
        cell.set_text_props(weight="bold")
        cell.set_facecolor("#EAEAEA")

ax.set_title(
    "Numerical comparison of PV imputation methods",
    fontsize=14,
    fontweight="bold",
    pad=25
)

plt.tight_layout()
plt.savefig("imputation_summary_table.png", dpi=300, bbox_inches="tight")
plt.show()



#=========================
#      Exercise 3
#=========================


import matplotlib.dates as mdates

target = "pv_mod1"

datasets = [df_original, df_deletion, df_median, df_knn]
for data in datasets:
    data.sort_index(inplace=True)

missing_counts = (
    df_original[target].isna().astype(int).rolling("3D").sum()
)

end_date = missing_counts.idxmax()
start_date = end_date - pd.Timedelta(days=3)

original = df_original.loc[start_date:end_date, target]
deletion = df_deletion.loc[start_date:end_date, target]
median = df_median.loc[start_date:end_date, target]
knn = df_knn.loc[start_date:end_date, target]

missing = original.isna()


fig, axes = plt.subplots(4, 1, figsize=(11, 7), sharex=True)

series = [
    (original, "Original data", False),
    (deletion, "After deletion", False),
    (median, "After median imputation", True),
    (knn, "After KNN imputation", True)
]

for ax, (data, title, show_missing) in zip(axes, series):
    ax.plot(data.index, data, color="steelblue", linewidth=0.8)

    if show_missing:
        ax.scatter(
            data.index[missing],
            data[missing],
            color="red",
            s=18,
            label="Imputed values",
            zorder=3
        )
        ax.legend(fontsize=8)

    ax.set_title(title, fontsize=10)
    ax.set_ylabel("PV production", fontsize=8)
    ax.grid(True, alpha=0.3)

axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=6))
axes[-1].xaxis.set_major_formatter(
    mdates.DateFormatter("%d.%m %H:00")
)

plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right")
axes[-1].set_xlabel("Date and time")

plt.suptitle(
    "PV production before and after missing value treatment",
    fontsize=12,
    fontweight="bold"
)

plt.tight_layout()
plt.show()



#=========================
#      Exercise 4
#=========================

radiation = (
    df_original["direct_radiation (W/m²)"] +
    df_original["diffuse_radiation (W/m²)"]
)

check = pd.DataFrame({
    "Original PV": df_original["pv_mod1"],
    "KNN PV": df_knn["pv_mod1"],
    "Irradiance (W/m²)": radiation
})

impossible = check[
    (check["Original PV"].isna()) &
    (check["Irradiance (W/m²)"] == 0) &
    (check["KNN PV"] > 0.01)
]

if not impossible.empty:
    timestamp = impossible.index[0]

    formatted_date = timestamp.strftime("%d.%m.%Y %H:%M")

    plt.figure(figsize=(7, 3))
    plt.bar(
        ["Irradiance", "KNN PV estimate"],
        [
            impossible.loc[timestamp, "Irradiance (W/m²)"],
            impossible.loc[timestamp, "KNN PV"]
        ]
    )

    plt.title(
        f"Physically impossible KNN estimate\n{formatted_date}"
    )
    plt.ylabel("Value")
    plt.tight_layout()
    plt.show()

else:
    print("No physically impossible estimates found.")





