"""Chart generation module for Restaurant Delivery Data Analysis."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from exploratory_data_analysis import load_cleaned_data


BASE_DIR = Path(__file__).resolve().parent.parent
CHARTS_DIR = BASE_DIR / "reports" / "charts"

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = ["#1d4ed8", "#0284c7", "#0d9488", "#d97706", "#dc2626", "#7c3aed"]


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    """Save figure to reports/charts/ and close cleanly."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    out = CHARTS_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_delivery_time_distribution(df: pd.DataFrame) -> Path:
    """01: Univariate distribution of delivery time (histogram + KDE + boxplot)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    mean_val = df["time_taken_min"].mean()
    median_val = df["time_taken_min"].median()

    sns.histplot(df["time_taken_min"], bins=25, kde=True, color="#1d4ed8", ax=axes[0])
    axes[0].axvline(mean_val, color="#dc2626", linestyle="--", linewidth=2, label=f"Mean: {mean_val:.2f} min")
    axes[0].axvline(median_val, color="#059669", linestyle="-.", linewidth=2, label=f"Median: {median_val:.1f} min")
    axes[0].set_title("Delivery Time Distribution (Histogram & KDE)", fontweight="bold")
    axes[0].set_xlabel("Delivery Time (minutes)")
    axes[0].set_ylabel("Number of Orders")
    axes[0].legend()

    sns.boxplot(x=df["time_taken_min"], color="#0284c7", ax=axes[1])
    axes[1].set_title("Delivery Time Spread & Quartiles", fontweight="bold")
    axes[1].set_xlabel("Delivery Time (minutes)")

    fig.suptitle("Univariate Analysis: Overall Delivery Time Performance", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "01_delivery_time_distribution.png")


def plot_city_analysis(df: pd.DataFrame) -> Path:
    """02: City zone and top/bottom city hub delivery time comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    zone_df = df.groupby("city")["time_taken_min"].mean().sort_values(ascending=False).reset_index()
    bars = sns.barplot(data=zone_df, x="city", y="time_taken_min", hue="city", palette="Blues_d", legend=False, ax=axes[0])
    for container in bars.containers:
        bars.bar_label(container, fmt="%.1f", padding=3)
    axes[0].set_title("Average Delivery Time by City Zone", fontweight="bold")
    axes[0].set_xlabel("City Zone")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].set_ylim(0, zone_df["time_taken_min"].max() * 1.18)

    hub_df = df.groupby("city_hub")["time_taken_min"].mean().sort_values(ascending=False)
    top_bottom = pd.concat([hub_df.head(6), hub_df.tail(6)]).reset_index()
    hub_bars = sns.barplot(data=top_bottom, y="city_hub", x="time_taken_min", hue="city_hub", palette="coolwarm_r", legend=False, ax=axes[1])
    for container in hub_bars.containers:
        hub_bars.bar_label(container, fmt="%.1f", padding=3)
    axes[1].set_title("Slowest 6 vs Fastest 6 City Hubs", fontweight="bold")
    axes[1].set_xlabel("Average Time Taken (min)")
    axes[1].set_ylabel("City Hub")
    axes[1].set_xlim(0, top_bottom["time_taken_min"].max() * 1.15)

    fig.suptitle("City-Wise Delivery Performance Analysis", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "02_city_zone_and_hub_analysis.png")


def plot_weather_analysis(df: pd.DataFrame) -> Path:
    """03: Delivery time across weather conditions."""
    order = df.groupby("weather_conditions")["time_taken_min"].mean().sort_values(ascending=False).index
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    mean_df = df.groupby("weather_conditions")["time_taken_min"].mean().loc[order].reset_index()
    bars = sns.barplot(data=mean_df, x="weather_conditions", y="time_taken_min", hue="weather_conditions", palette="viridis", legend=False, ax=axes[0])
    for container in bars.containers:
        bars.bar_label(container, fmt="%.2f", padding=3)
    axes[0].set_title("Mean Delivery Time by Weather Condition", fontweight="bold")
    axes[0].set_xlabel("Weather Condition")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylim(0, mean_df["time_taken_min"].max() * 1.16)

    sns.boxplot(data=df, x="weather_conditions", y="time_taken_min", order=order, hue="weather_conditions", palette="viridis", legend=False, ax=axes[1])
    axes[1].set_title("Delivery Time Distribution by Weather", fontweight="bold")
    axes[1].set_xlabel("Weather Condition")
    axes[1].set_ylabel("Time Taken (min)")
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("Weather Impact on Delivery Duration", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "03_weather_impact_analysis.png")


def plot_traffic_analysis(df: pd.DataFrame) -> Path:
    """04: Road traffic density impact on delivery time and order volume."""
    traffic_order = ["Jam", "High", "Medium", "Low"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    grp = df.groupby("road_traffic_density")["time_taken_min"].agg(["mean", "count"]).reindex(traffic_order).reset_index()
    bars = sns.barplot(data=grp, x="road_traffic_density", y="mean", hue="road_traffic_density", palette="Reds_r", legend=False, ax=axes[0])
    for container in bars.containers:
        bars.bar_label(container, fmt="%.2f", padding=3)
    axes[0].set_title("Average Delivery Time by Traffic Density", fontweight="bold")
    axes[0].set_xlabel("Road Traffic Density")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].set_ylim(0, grp["mean"].max() * 1.16)

    sns.violinplot(data=df, x="road_traffic_density", y="time_taken_min", order=traffic_order, hue="road_traffic_density", palette="Reds_r", legend=False, ax=axes[1])
    axes[1].set_title("Delivery Time Spread by Traffic Density", fontweight="bold")
    axes[1].set_xlabel("Road Traffic Density")
    axes[1].set_ylabel("Time Taken (min)")

    fig.suptitle("Traffic Density Impact Analysis", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "04_traffic_impact_analysis.png")


def plot_vehicle_analysis(df: pd.DataFrame) -> Path:
    """05: Vehicle type and vehicle condition impact on delivery performance."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    vtype = df.groupby("type_of_vehicle")["time_taken_min"].mean().sort_values(ascending=False).reset_index()
    b1 = sns.barplot(data=vtype, x="type_of_vehicle", y="time_taken_min", hue="type_of_vehicle", palette="Set2", legend=False, ax=axes[0])
    for c in b1.containers:
        b1.bar_label(c, fmt="%.2f", padding=3)
    axes[0].set_title("Mean Delivery Time by Vehicle Type", fontweight="bold")
    axes[0].set_xlabel("Vehicle Type")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].set_ylim(0, vtype["time_taken_min"].max() * 1.16)

    vcond = df.groupby("vehicle_condition_label")["time_taken_min"].mean().reindex(
        ["Poor (0)", "Fair (1)", "Good (2)", "Excellent (3)"]
    ).reset_index()
    b2 = sns.barplot(data=vcond, x="vehicle_condition_label", y="time_taken_min", hue="vehicle_condition_label", palette="crest", legend=False, ax=axes[1])
    for c in b2.containers:
        b2.bar_label(c, fmt="%.2f", padding=3)
    axes[1].set_title("Mean Delivery Time by Vehicle Condition", fontweight="bold")
    axes[1].set_xlabel("Vehicle Condition Score")
    axes[1].set_ylabel("Average Time Taken (min)")
    axes[1].set_ylim(0, vcond["time_taken_min"].max() * 1.16)

    fig.suptitle("Vehicle-Wise Delivery Performance Analysis", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "05_vehicle_type_and_condition.png")


def plot_batching_and_festival(df: pd.DataFrame) -> Path:
    """06: Impact of multiple deliveries and festival season."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    mult = df.groupby("multiple_deliveries")["time_taken_min"].mean().reset_index()
    mult["multiple_deliveries"] = mult["multiple_deliveries"].astype(str)
    b1 = sns.barplot(data=mult, x="multiple_deliveries", y="time_taken_min", hue="multiple_deliveries", palette="Oranges", legend=False, ax=axes[0])
    for c in b1.containers:
        b1.bar_label(c, fmt="%.2f", padding=3)
    axes[0].set_title("Average Delivery Time by Multiple Deliveries", fontweight="bold")
    axes[0].set_xlabel("Number of Batched Deliveries")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].set_ylim(0, mult["time_taken_min"].max() * 1.15)

    fest = df.groupby("festival")["time_taken_min"].mean().reindex(["No", "Yes"]).reset_index()
    b2 = sns.barplot(data=fest, x="festival", y="time_taken_min", hue="festival", palette=["#0284c7", "#dc2626"], legend=False, ax=axes[1])
    for c in b2.containers:
        b2.bar_label(c, fmt="%.2f", padding=3)
    axes[1].set_title("Average Delivery Time: Non-Festival vs Festival", fontweight="bold")
    axes[1].set_xlabel("Festival Season")
    axes[1].set_ylabel("Average Time Taken (min)")
    axes[1].set_ylim(0, fest["time_taken_min"].max() * 1.15)

    fig.suptitle("Batching & Festival Season Surge Impact", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "06_multiple_deliveries_and_festival.png")


def plot_order_type_and_shift(df: pd.DataFrame) -> Path:
    """07: Delivery time by order type and time of day."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    ord_df = df.groupby("type_of_order")["time_taken_min"].mean().sort_values(ascending=False).reset_index()
    b1 = sns.barplot(data=ord_df, x="type_of_order", y="time_taken_min", hue="type_of_order", palette="pastel", legend=False, ax=axes[0])
    for c in b1.containers:
        b1.bar_label(c, fmt="%.2f", padding=3)
    axes[0].set_title("Average Delivery Time by Order Type", fontweight="bold")
    axes[0].set_xlabel("Type of Order")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].set_ylim(0, ord_df["time_taken_min"].max() * 1.16)

    tod_order = ["Morning", "Afternoon", "Evening", "Night"]
    tod_df = df.groupby("time_of_day")["time_taken_min"].mean().reindex(tod_order).reset_index()
    b2 = sns.barplot(data=tod_df, x="time_of_day", y="time_taken_min", hue="time_of_day", palette="magma_r", legend=False, ax=axes[1])
    for c in b2.containers:
        b2.bar_label(c, fmt="%.2f", padding=3)
    axes[1].set_title("Average Delivery Time by Time of Day", fontweight="bold")
    axes[1].set_xlabel("Shift / Time Window")
    axes[1].set_ylabel("Average Time Taken (min)")
    axes[1].set_ylim(0, tod_df["time_taken_min"].max() * 1.16)

    fig.suptitle("Order Type & Time-of-Day Analysis", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "07_order_type_and_time_of_day.png")


def plot_rider_performance(df: pd.DataFrame) -> Path:
    """08: Delivery person ratings and age bands vs average delivery time."""
    temp = df.copy()
    temp["rating_band"] = pd.cut(
        temp["delivery_person_ratings"],
        bins=[0, 4.0, 4.4, 4.7, 5.0],
        labels=["<=4.0", "4.1-4.4", "4.5-4.7", "4.8-5.0"],
    )
    temp["age_band"] = pd.cut(
        temp["delivery_person_age"],
        bins=[17, 25, 30, 35, 55],
        labels=["20-25", "26-30", "31-35", "36-50"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    r_df = temp.groupby("rating_band", observed=False)["time_taken_min"].mean().reset_index()
    b1 = sns.barplot(data=r_df, x="rating_band", y="time_taken_min", hue="rating_band", palette="RdYlGn", legend=False, ax=axes[0])
    for c in b1.containers:
        b1.bar_label(c, fmt="%.2f", padding=3)
    axes[0].set_title("Delivery Time by Rider Rating Band", fontweight="bold")
    axes[0].set_xlabel("Delivery Person Rating Band")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].set_ylim(0, r_df["time_taken_min"].max() * 1.15)

    a_df = temp.groupby("age_band", observed=False)["time_taken_min"].mean().reset_index()
    b2 = sns.barplot(data=a_df, x="age_band", y="time_taken_min", hue="age_band", palette="Blues", legend=False, ax=axes[1])
    for c in b2.containers:
        b2.bar_label(c, fmt="%.2f", padding=3)
    axes[1].set_title("Delivery Time by Rider Age Band", fontweight="bold")
    axes[1].set_xlabel("Delivery Person Age Band")
    axes[1].set_ylabel("Average Time Taken (min)")
    axes[1].set_ylim(0, a_df["time_taken_min"].max() * 1.15)

    fig.suptitle("Rider Ratings & Age vs Delivery Performance", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "08_rider_rating_and_age_vs_time.png")


def plot_distance_analysis(df: pd.DataFrame) -> Path:
    """09: Haversine delivery distance bucket & continuous trend vs delivery time."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    bucket_order = ["Short (<5 km)", "Medium (5-10 km)", "Long (10-15 km)", "Very Long (>15 km)"]
    b_df = df.groupby("distance_bucket")["time_taken_min"].mean().reindex(bucket_order).reset_index()
    b1 = sns.barplot(data=b_df, x="distance_bucket", y="time_taken_min", hue="distance_bucket", palette="YlOrRd", legend=False, ax=axes[0])
    for c in b1.containers:
        b1.bar_label(c, fmt="%.2f", padding=3)
    axes[0].set_title("Mean Delivery Time by Distance Bucket", fontweight="bold")
    axes[0].set_xlabel("Delivery Distance Bucket")
    axes[0].set_ylabel("Average Time Taken (min)")
    axes[0].tick_params(axis="x", rotation=12)
    axes[0].set_ylim(0, b_df["time_taken_min"].max() * 1.15)

    sample = df.sample(n=min(4000, len(df)), random_state=42)
    sns.regplot(
        data=sample,
        x="delivery_distance_km",
        y="time_taken_min",
        scatter_kws={"alpha": 0.18, "s": 14, "color": "#0284c7"},
        line_kws={"color": "#dc2626", "linewidth": 2},
        ax=axes[1],
    )
    axes[1].set_title("Distance vs Delivery Time Trend (Sample n=4,000)", fontweight="bold")
    axes[1].set_xlabel("Haversine Distance (km)")
    axes[1].set_ylabel("Time Taken (min)")

    fig.suptitle("Delivery Distance Impact Analysis", fontsize=14, fontweight="bold", y=1.02)
    return _save_fig(fig, "09_distance_vs_delivery_time.png")


def plot_multivariate_heatmap(df: pd.DataFrame) -> Path:
    """10: Multivariate heatmap of weather conditions x road traffic density."""
    pivot = df.pivot_table(
        index="weather_conditions",
        columns="road_traffic_density",
        values="time_taken_min",
        aggfunc="mean",
    )[["Low", "Medium", "High", "Jam"]]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5, ax=ax, cbar_kws={"label": "Mean Time Taken (min)"})
    ax.set_title("Multivariate Analysis: Weather Conditions × Traffic Density", fontsize=13, fontweight="bold")
    ax.set_xlabel("Road Traffic Density")
    ax.set_ylabel("Weather Condition")
    return _save_fig(fig, "10_multivariate_weather_traffic_heatmap.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> Path:
    """11: Pearson correlation matrix heatmap across numeric variables."""
    corr_cols = [
        "time_taken_min",
        "delivery_person_age",
        "delivery_person_ratings",
        "delivery_distance_km",
        "vehicle_condition",
        "multiple_deliveries",
        "prep_time_min",
        "order_hour",
    ]
    corr = df[corr_cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9.5, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Pearson Correlation Matrix (Numeric Features)", fontsize=13, fontweight="bold")
    return _save_fig(fig, "11_correlation_heatmap.png")


def plot_outlier_boxplots(df: pd.DataFrame) -> Path:
    """12: Outlier detection boxplots across numeric variables."""
    cols = [
        ("time_taken_min", "Time Taken (min)"),
        ("delivery_person_ratings", "Rider Ratings"),
        ("delivery_person_age", "Rider Age (yrs)"),
        ("delivery_distance_km", "Distance (km)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (col, label), color in zip(axes.flat, cols, PALETTE[:4]):
        sns.boxplot(x=df[col], color=color, ax=ax)
        ax.set_title(f"Outlier Check: {label}", fontweight="bold")
        ax.set_xlabel(label)
    fig.suptitle("IQR Outlier Detection Across Core Numeric Features", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, "12_outlier_detection_boxplots.png")


def generate_all_charts() -> list[Path]:
    """Load cleaned_train.csv and generate all 12 EDA visualization charts."""
    df = load_cleaned_data()
    chart_funcs = [
        plot_delivery_time_distribution,
        plot_city_analysis,
        plot_weather_analysis,
        plot_traffic_analysis,
        plot_vehicle_analysis,
        plot_batching_and_festival,
        plot_order_type_and_shift,
        plot_rider_performance,
        plot_distance_analysis,
        plot_multivariate_heatmap,
        plot_correlation_heatmap,
        plot_outlier_boxplots,
    ]
    saved: list[Path] = []
    for func in chart_funcs:
        path = func(df)
        saved.append(path)
        print(f"Generated chart: {path.name}")
    return saved


if __name__ == "__main__":
    generate_all_charts()
