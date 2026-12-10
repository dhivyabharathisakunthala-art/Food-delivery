"""Exploratory Data Analysis (EDA) module for Restaurant Delivery Data Analysis."""

import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CLEANED_TRAIN_PATH = BASE_DIR / "dataset" / "cleaned_train.csv"
REPORTS_DIR = BASE_DIR / "reports"


def load_cleaned_data(file_path: Path | None = None) -> pd.DataFrame:
    """Load the cleaned training dataset for EDA.

    Args:
        file_path: Optional override path to cleaned_train.csv.

    Returns:
        Cleaned DataFrame with parsed order_date.
    """
    path = file_path or CLEANED_TRAIN_PATH
    if not path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")
    df = pd.read_csv(path, parse_dates=["order_date"])
    return df


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics including skewness for core numeric columns."""
    num_cols = [
        "time_taken_min",
        "delivery_person_age",
        "delivery_person_ratings",
        "delivery_distance_km",
        "prep_time_min",
        "multiple_deliveries",
        "vehicle_condition",
        "order_hour",
    ]
    stats = df[num_cols].describe().T
    stats["median"] = df[num_cols].median()
    stats["skewness"] = df[num_cols].skew()
    return stats[["count", "mean", "std", "min", "25%", "median", "75%", "max", "skewness"]].round(3)


def perform_univariate_analysis(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Generate frequency and percentage tables for key categorical variables."""
    cat_cols = [
        "city",
        "weather_conditions",
        "road_traffic_density",
        "type_of_vehicle",
        "vehicle_condition_label",
        "type_of_order",
        "multiple_deliveries",
        "festival",
        "time_of_day",
        "delivery_speed_tier",
    ]
    tables: dict[str, pd.DataFrame] = {}
    for col in cat_cols:
        counts = df[col].value_counts()
        pct = (counts / len(df) * 100).round(2)
        tables[col] = pd.DataFrame({"count": counts, "percentage": pct})
    return tables


def perform_bivariate_analysis(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute grouped delivery time performance across operational and external factors."""
    group_cols = [
        "city",
        "city_hub",
        "weather_conditions",
        "road_traffic_density",
        "type_of_vehicle",
        "vehicle_condition",
        "multiple_deliveries",
        "festival",
        "type_of_order",
        "distance_bucket",
        "time_of_day",
    ]
    results: dict[str, pd.DataFrame] = {}
    for col in group_cols:
        grp = (
            df.groupby(col, observed=False)["time_taken_min"]
            .agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
            .round(2)
            .sort_values("mean", ascending=False)
        )
        results[col] = grp

    # Rating & age bands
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
    for band_col in ["rating_band", "age_band"]:
        results[band_col] = (
            temp.groupby(band_col, observed=False)["time_taken_min"]
            .agg(count="count", mean="mean", median="median", std="std")
            .round(2)
        )

    return results


def perform_multivariate_analysis(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute multi-dimensional pivot tables for mean delivery time."""
    weather_traffic = (
        df.pivot_table(
            index="weather_conditions",
            columns="road_traffic_density",
            values="time_taken_min",
            aggfunc="mean",
        )
        .round(2)
    )
    vehicle_cond = (
        df.pivot_table(
            index="type_of_vehicle",
            columns="vehicle_condition",
            values="time_taken_min",
            aggfunc="mean",
        )
        .round(2)
    )
    city_multi = (
        df.pivot_table(
            index="city",
            columns="multiple_deliveries",
            values="time_taken_min",
            aggfunc="mean",
        )
        .round(2)
    )
    return {
        "weather_x_traffic": weather_traffic,
        "vehicle_x_condition": vehicle_cond,
        "city_x_multiple_deliveries": city_multi,
    }


def perform_correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Pearson correlation matrix across numerical columns."""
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
    return df[corr_cols].corr(method="pearson").round(4)


def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Detect outliers using the 1.5 * IQR rule on core numerical variables."""
    cols = [
        "time_taken_min",
        "delivery_person_age",
        "delivery_person_ratings",
        "delivery_distance_km",
        "prep_time_min",
    ]
    rows: list[dict[str, Any]] = []
    for col in cols:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (df[col] < lower) | (df[col] > upper)
        outlier_count = int(outlier_mask.sum())
        rows.append(
            {
                "column": col,
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "iqr": round(iqr, 3),
                "lower_bound": round(lower, 3),
                "upper_bound": round(upper, 3),
                "outlier_count": outlier_count,
                "outlier_pct": round(outlier_count / len(df) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def run_eda(save_summary_json: bool = True) -> dict[str, Any]:
    """Execute complete EDA workflow and optionally persist summary JSON."""
    df = load_cleaned_data()
    desc_stats = compute_descriptive_statistics(df)
    univariate = perform_univariate_analysis(df)
    bivariate = perform_bivariate_analysis(df)
    multivariate = perform_multivariate_analysis(df)
    corr = perform_correlation_analysis(df)
    outliers = detect_outliers_iqr(df)

    print("\n=== 1. DESCRIPTIVE STATISTICS ===")
    print(desc_stats.to_string())

    print("\n=== 2. UNIVARIATE DISTRIBUTIONS (SELECTED) ===")
    for key in ["city", "weather_conditions", "road_traffic_density", "type_of_vehicle", "festival", "delivery_speed_tier"]:
        print(f"\n-- {key} --")
        print(univariate[key].to_string())

    print("\n=== 3. BIVARIATE ANALYSIS (MEAN TIME TAKEN IN MIN) ===")
    for key in [
        "city",
        "weather_conditions",
        "road_traffic_density",
        "type_of_vehicle",
        "vehicle_condition",
        "multiple_deliveries",
        "festival",
        "type_of_order",
        "distance_bucket",
        "time_of_day",
        "rating_band",
        "age_band",
    ]:
        print(f"\n-- By {key} --")
        print(bivariate[key].to_string())

    print("\n-- Top & Bottom City Hubs --")
    print(bivariate["city_hub"].head(5).to_string())
    print(bivariate["city_hub"].tail(5).to_string())

    print("\n=== 4. MULTIVARIATE PIVOT TABLES ===")
    print("\n-- Weather x Road Traffic (Mean Time Taken min) --")
    print(multivariate["weather_x_traffic"].to_string())
    print("\n-- Vehicle x Condition (Mean Time Taken min) --")
    print(multivariate["vehicle_x_condition"].to_string())

    print("\n=== 5. CORRELATION MATRIX ===")
    print(corr.to_string())

    print("\n=== 6. OUTLIER DETECTION (IQR METHOD) ===")
    print(outliers.to_string(index=False))

    if save_summary_json:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "row_count": int(len(df)),
            "descriptive_statistics": desc_stats.to_dict(orient="index"),
            "bivariate": {k: v.to_dict(orient="index") for k, v in bivariate.items()},
            "multivariate": {
                k: v.where(pd.notna(v), None).to_dict(orient="index")
                for k, v in multivariate.items()
            },
            "correlation": corr.to_dict(),
            "outliers": outliers.to_dict(orient="records"),
        }
        out_json = REPORTS_DIR / "eda_summary.json"
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved EDA summary JSON: {out_json}")

    return {
        "descriptive_statistics": desc_stats,
        "univariate": univariate,
        "bivariate": bivariate,
        "multivariate": multivariate,
        "correlation": corr,
        "outliers": outliers,
    }


if __name__ == "__main__":
    run_eda(save_summary_json=True)
