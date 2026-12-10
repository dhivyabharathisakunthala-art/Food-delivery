"""Data cleaning functions for standardizing formats, types, and missing values."""

from typing import Any
import numpy as np
import pandas as pd


COLUMN_RENAME_MAP = {
    "ID": "order_id",
    "Delivery_person_ID": "delivery_person_id",
    "Delivery_person_Age": "delivery_person_age",
    "Delivery_person_Ratings": "delivery_person_ratings",
    "Restaurant_latitude": "restaurant_latitude",
    "Restaurant_longitude": "restaurant_longitude",
    "Delivery_location_latitude": "delivery_location_latitude",
    "Delivery_location_longitude": "delivery_location_longitude",
    "Order_Date": "order_date",
    "Time_Orderd": "time_ordered",
    "Time_Order_picked": "time_order_picked",
    "Weatherconditions": "weather_conditions",
    "Road_traffic_density": "road_traffic_density",
    "Vehicle_condition": "vehicle_condition",
    "Type_of_order": "type_of_order",
    "Type_of_vehicle": "type_of_vehicle",
    "multiple_deliveries": "multiple_deliveries",
    "Festival": "festival",
    "City": "city",
    "Time_taken(min)": "time_taken_min",
}

NULL_TOKENS = {"NaN", "nan", "None", "null", "", "conditions NaN"}


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw columns into consistent snake_case identifiers.

    Args:
        df: Input DataFrame with raw column names.

    Returns:
        DataFrame copy with standardized column names.
    """
    cleaned = df.copy()
    rename_dict = {k: v for k, v in COLUMN_RENAME_MAP.items() if k in cleaned.columns}
    cleaned = cleaned.rename(columns=rename_dict)
    return cleaned


def clean_strings_and_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace, remove prefixes, fix typos, and convert string nulls to NaN.

    Args:
        df: DataFrame with standardized column names.

    Returns:
        DataFrame with normalized string fields and true NaN values.
    """
    cleaned = df.copy()

    for col in cleaned.columns:
        if pd.api.types.is_string_dtype(cleaned[col]) or cleaned[col].dtype == object:
            series = cleaned[col].astype("string").str.strip()
            series = series.replace(list(NULL_TOKENS), pd.NA)
            cleaned[col] = series

    if "weather_conditions" in cleaned.columns:
        cleaned["weather_conditions"] = (
            cleaned["weather_conditions"]
            .str.replace(r"^conditions\s+", "", regex=True)
            .str.strip()
            .replace("NaN", pd.NA)
        )

    if "time_taken_min" in cleaned.columns:
        cleaned["time_taken_min"] = (
            cleaned["time_taken_min"]
            .str.replace(r"^\(min\)\s*", "", regex=True)
            .str.strip()
        )

    if "city" in cleaned.columns:
        cleaned["city"] = cleaned["city"].replace({"Metropolitian": "Metropolitan"})

    return cleaned


def convert_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numerical and date columns into proper pandas/NumPy data types.

    Args:
        df: DataFrame with cleaned string tokens.

    Returns:
        DataFrame with typed numerical and datetime columns.
    """
    typed = df.copy()

    float_cols = [
        "delivery_person_age",
        "delivery_person_ratings",
        "restaurant_latitude",
        "restaurant_longitude",
        "delivery_location_latitude",
        "delivery_location_longitude",
        "multiple_deliveries",
        "vehicle_condition",
        "time_taken_min",
    ]
    for col in float_cols:
        if col in typed.columns:
            typed[col] = pd.to_numeric(typed[col], errors="coerce")

    if "order_date" in typed.columns:
        typed["order_date"] = pd.to_datetime(
            typed["order_date"], format="%d-%m-%Y", errors="coerce"
        )

    return typed


def handle_anomalies_and_missing(
    df: pd.DataFrame, reference_medians: dict[str, float] | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remediate invalid values, duplicates, and missing data without dropping valid orders.

    Args:
        df: Typed DataFrame ready for anomaly remediation and imputation.
        reference_medians: Optional medians learned from train set to apply to test set.

    Returns:
        Tuple of (cleaned DataFrame, cleaning audit log dictionary).
    """
    cleaned = df.copy()
    audit: dict[str, Any] = {}

    # 1. Remove exact duplicate rows if present
    dup_count = int(cleaned.duplicated().sum())
    if dup_count > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    audit["duplicates_removed"] = dup_count

    # 2. Remediate impossible rating (> 5.0) and underage rider age (< 18)
    # Preserves order records instead of deleting rows; anomalous values become NaN and are imputed.
    invalid_ratings = int((cleaned["delivery_person_ratings"] > 5.0).sum())
    cleaned.loc[cleaned["delivery_person_ratings"] > 5.0, "delivery_person_ratings"] = np.nan

    underage_riders = int((cleaned["delivery_person_age"] < 18).sum())
    cleaned.loc[cleaned["delivery_person_age"] < 18, "delivery_person_age"] = np.nan
    audit["invalid_ratings_replaced"] = invalid_ratings
    audit["underage_ages_replaced"] = underage_riders

    # 3. Fix negative restaurant coordinates (sign inversion) and flag (0, 0) coordinates
    neg_lat = int((cleaned["restaurant_latitude"] < 0).sum())
    neg_lon = int((cleaned["restaurant_longitude"] < 0).sum())
    cleaned["restaurant_latitude"] = cleaned["restaurant_latitude"].abs()
    cleaned["restaurant_longitude"] = cleaned["restaurant_longitude"].abs()
    cleaned["delivery_location_latitude"] = cleaned["delivery_location_latitude"].abs()
    cleaned["delivery_location_longitude"] = cleaned["delivery_location_longitude"].abs()

    cleaned["is_zero_gps"] = (cleaned["restaurant_latitude"] == 0) & (
        cleaned["restaurant_longitude"] == 0
    )
    audit["negative_lat_fixed"] = neg_lat
    audit["negative_lon_fixed"] = neg_lon
    audit["zero_gps_flagged"] = int(cleaned["is_zero_gps"].sum())

    # 4. Track missingness before imputation
    audit["missing_before_imputation"] = {
        col: int(cleaned[col].isna().sum())
        for col in cleaned.columns
        if cleaned[col].isna().sum() > 0
    }

    # 5. Impute numeric columns with median
    medians_used: dict[str, float] = {}
    for col in ["delivery_person_age", "delivery_person_ratings", "multiple_deliveries"]:
        if col in cleaned.columns:
            med = (
                reference_medians[col]
                if reference_medians and col in reference_medians
                else float(cleaned[col].median())
            )
            medians_used[col] = med
            cleaned[col] = cleaned[col].fillna(med)

    cleaned["delivery_person_age"] = cleaned["delivery_person_age"].round().astype("int64")
    cleaned["multiple_deliveries"] = cleaned["multiple_deliveries"].round().astype("int64")
    cleaned["vehicle_condition"] = cleaned["vehicle_condition"].round().astype("int64")
    if "time_taken_min" in cleaned.columns:
        cleaned["time_taken_min"] = cleaned["time_taken_min"].round().astype("int64")

    # 6. Extract city_code first so missing city zones can be imputed by city hub mode
    cleaned["city_code"] = (
        cleaned["delivery_person_id"].astype(str).str.extract(r"^([A-Z]+)RES")[0]
    )

    if "city" in cleaned.columns and cleaned["city"].isna().any():
        city_modes = (
            cleaned.dropna(subset=["city"])
            .groupby("city_code")["city"]
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "Metropolitan")
            .to_dict()
        )
        overall_city_mode = cleaned["city"].mode().iloc[0]
        cleaned["city"] = cleaned["city"].fillna(
            cleaned["city_code"].map(city_modes).fillna(overall_city_mode)
        )

    # 7. Impute remaining categorical columns using mode
    for col in ["weather_conditions", "road_traffic_density", "festival"]:
        if col in cleaned.columns and cleaned[col].isna().any():
            mode_val = cleaned[col].mode().iloc[0]
            cleaned[col] = cleaned[col].fillna(mode_val)

    # 8. Flag and impute missing time_ordered from time_order_picked minus median prep time
    cleaned["time_ordered_missing_flag"] = cleaned["time_ordered"].isna()
    t_ord = pd.to_timedelta(cleaned["time_ordered"], errors="coerce")
    t_pick = pd.to_timedelta(cleaned["time_order_picked"], errors="coerce")
    raw_prep = (t_pick - t_ord).dt.total_seconds() / 60.0
    raw_prep = raw_prep.where(raw_prep >= 0, raw_prep + 1440.0)

    median_prep = (
        reference_medians["prep_time_min"]
        if reference_medians and "prep_time_min" in reference_medians
        else float(raw_prep.median())
    )
    medians_used["prep_time_min"] = median_prep

    if cleaned["time_ordered_missing_flag"].any():
        imputed_td = (t_pick - pd.to_timedelta(median_prep, unit="m")) % pd.Timedelta(days=1)
        imputed_str = imputed_td.apply(
            lambda x: f"{int(x.components.hours):02d}:{int(x.components.minutes):02d}:{int(x.components.seconds):02d}"
            if pd.notna(x)
            else pd.NA
        )
        cleaned.loc[cleaned["time_ordered_missing_flag"], "time_ordered"] = imputed_str[
            cleaned["time_ordered_missing_flag"]
        ]

    audit["medians_used"] = medians_used
    return cleaned, audit
