"""Feature engineering and data transformation module."""

import numpy as np
import pandas as pd


CITY_NAME_MAP = {
    "AGR": "Agra",
    "ALH": "Allahabad",
    "AURG": "Aurangabad",
    "BANG": "Bangalore",
    "BHP": "Bhopal",
    "CHEN": "Chennai",
    "COIMB": "Coimbatore",
    "DEH": "Dehradun",
    "GOA": "Goa",
    "HYD": "Hyderabad",
    "INDO": "Indore",
    "JAP": "Jaipur",
    "KNP": "Kanpur",
    "KOC": "Kochi",
    "KOL": "Kolkata",
    "LUDH": "Ludhiana",
    "MUM": "Mumbai",
    "MYS": "Mysore",
    "PUNE": "Pune",
    "RANCHI": "Ranchi",
    "SUR": "Surat",
    "VAD": "Vadodara",
}


def haversine_distance_km(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in kilometers using the Haversine formula.

    Args:
        lat1: Restaurant latitude in degrees.
        lon1: Restaurant longitude in degrees.
        lat2: Delivery latitude in degrees.
        lon2: Delivery longitude in degrees.

    Returns:
        Distance series in kilometers rounded to 2 decimal places.
    """
    earth_radius_km = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(a))
    return (earth_radius_km * c).round(2)


def _categorize_time_of_day(hour: float) -> str:
    """Map hour of day (0-23) into operational meal/shift windows."""
    if pd.isna(hour):
        return "Unknown"
    h = int(hour)
    if 6 <= h < 12:
        return "Morning"
    if 12 <= h < 17:
        return "Afternoon"
    if 17 <= h < 22:
        return "Evening"
    return "Night"


def transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived geospatial, temporal, and categorical features.

    Args:
        df: Cleaned DataFrame from data_cleaning.

    Returns:
        Transformed DataFrame ready for EDA and dashboard consumption.
    """
    transformed = df.copy()

    # 1. Human-readable city hub from city_code
    if "city_code" not in transformed.columns:
        transformed["city_code"] = (
            transformed["delivery_person_id"].astype(str).str.extract(r"^([A-Z]+)RES")[0]
        )
    transformed["city_hub"] = transformed["city_code"].map(CITY_NAME_MAP).fillna(
        transformed["city_code"]
    )

    # 2. Geospatial Haversine distance (km) and distance buckets
    transformed["delivery_distance_km"] = haversine_distance_km(
        transformed["restaurant_latitude"],
        transformed["restaurant_longitude"],
        transformed["delivery_location_latitude"],
        transformed["delivery_location_longitude"],
    )
    transformed["distance_bucket"] = pd.cut(
        transformed["delivery_distance_km"],
        bins=[0, 5, 10, 15, 100],
        labels=["Short (<5 km)", "Medium (5-10 km)", "Long (10-15 km)", "Very Long (>15 km)"],
    ).astype(str)

    # 3. Preparation time in minutes (with midnight rollover handling)
    t_ord = pd.to_timedelta(transformed["time_ordered"], errors="coerce")
    t_pick = pd.to_timedelta(transformed["time_order_picked"], errors="coerce")
    prep_min = (t_pick - t_ord).dt.total_seconds() / 60.0
    prep_min = prep_min.where(prep_min >= 0, prep_min + 1440.0)
    transformed["prep_time_min"] = prep_min.round(1)

    # 4. Date and time features
    transformed["order_day_name"] = transformed["order_date"].dt.day_name()
    transformed["order_month"] = transformed["order_date"].dt.month_name()
    transformed["is_weekend"] = transformed["order_date"].dt.dayofweek >= 5
    transformed["order_hour"] = t_pick.dt.components["hours"].astype("int64")
    transformed["time_of_day"] = transformed["order_hour"].apply(_categorize_time_of_day)

    # 5. Vehicle condition readable label
    condition_labels = {
        0: "Poor (0)",
        1: "Fair (1)",
        2: "Good (2)",
        3: "Excellent (3)",
    }
    transformed["vehicle_condition_label"] = (
        transformed["vehicle_condition"].map(condition_labels).fillna("Unknown")
    )

    # 6. Delivery speed tier for labeled data
    if "time_taken_min" in transformed.columns:
        transformed["delivery_speed_tier"] = pd.cut(
            transformed["time_taken_min"],
            bins=[0, 20, 30, 120],
            labels=["Fast (<=20 min)", "Moderate (21-30 min)", "Slow (>30 min)"],
        ).astype(str)

    return transformed
