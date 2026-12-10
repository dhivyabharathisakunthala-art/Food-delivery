"""Flask backend API and web server for the Restaurant Delivery Dashboard."""

from pathlib import Path
from typing import Any
from flask import Flask, jsonify, request, send_from_directory
import pandas as pd

from data_preprocessing import run_preprocessing_pipeline


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
CLEANED_TRAIN_PATH = DATASET_DIR / "cleaned_train.csv"
FRONTEND_DIR = BASE_DIR / "frontend"


def load_or_build_dataset() -> pd.DataFrame:
    """Load cleaned_train.csv, running preprocessing automatically if missing."""
    if not CLEANED_TRAIN_PATH.exists():
        run_preprocessing_pipeline(dataset_dir=DATASET_DIR, verbose=False)
    df = pd.read_csv(CLEANED_TRAIN_PATH)
    return df


DF_CACHE = load_or_build_dataset()

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
)


@app.after_request
def add_cors_headers(response):
    """Allow local dashboard requests across ports if opened externally."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    return response


def _apply_filters(df: pd.DataFrame, args: dict[str, str]) -> pd.DataFrame:
    """Filter delivery records based on optional dashboard query parameters."""
    filtered = df
    filter_mapping = {
        "city": "city",
        "city_hub": "city_hub",
        "weather": "weather_conditions",
        "traffic": "road_traffic_density",
        "vehicle": "type_of_vehicle",
        "order_type": "type_of_order",
        "festival": "festival",
    }
    for param, col in filter_mapping.items():
        val = args.get(param, "").strip()
        if val and val.lower() != "all":
            filtered = filtered[filtered[col] == val]
    return filtered


def _aggregate_group(
    df: pd.DataFrame, col: str, order: list[str] | None = None
) -> dict[str, list[Any]]:
    """Aggregate count and mean delivery time for a categorical column."""
    if df.empty:
        return {"labels": [], "avg_time": [], "counts": []}

    grouped = (
        df.groupby(col)["time_taken_min"]
        .agg(avg_time="mean", counts="count")
        .round(2)
    )
    if order:
        grouped = grouped.reindex([item for item in order if item in grouped.index])
    else:
        grouped = grouped.sort_values("avg_time", ascending=False)

    return {
        "labels": [str(idx) for idx in grouped.index],
        "avg_time": [float(v) for v in grouped["avg_time"].tolist()],
        "counts": [int(v) for v in grouped["counts"].tolist()],
    }


def _compute_distribution(df: pd.DataFrame) -> dict[str, list[Any]]:
    """Compute delivery time histogram buckets across 5-minute intervals."""
    bins = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55]
    labels = [
        "10-14 min",
        "15-19 min",
        "20-24 min",
        "25-29 min",
        "30-34 min",
        "35-39 min",
        "40-44 min",
        "45-49 min",
        "50-54 min",
    ]
    if df.empty:
        return {"labels": labels, "counts": [0] * len(labels)}

    bucketed = pd.cut(df["time_taken_min"], bins=bins, labels=labels, right=False)
    counts = bucketed.value_counts().reindex(labels, fill_value=0)
    return {
        "labels": labels,
        "counts": [int(v) for v in counts.tolist()],
    }


@app.route("/")
def serve_index():
    """Serve the frontend dashboard index.html."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health")
def api_health():
    """Return service status and total loaded record count."""
    return jsonify({"status": "ok", "total_records": int(len(DF_CACHE))})


@app.route("/api/filters")
def api_filters():
    """Return distinct dropdown options for interactive dashboard filters."""
    return jsonify(
        {
            "cities": sorted(DF_CACHE["city"].dropna().unique().tolist()),
            "city_hubs": sorted(DF_CACHE["city_hub"].dropna().unique().tolist()),
            "weather_conditions": sorted(
                DF_CACHE["weather_conditions"].dropna().unique().tolist()
            ),
            "road_traffic_density": ["Low", "Medium", "High", "Jam"],
            "type_of_vehicle": sorted(
                DF_CACHE["type_of_vehicle"].dropna().unique().tolist()
            ),
            "type_of_order": sorted(
                DF_CACHE["type_of_order"].dropna().unique().tolist()
            ),
            "festival": ["No", "Yes"],
        }
    )


@app.route("/api/dashboard")
def api_dashboard():
    """Compute KPI metrics and aggregated chart payloads for active filters."""
    filtered = _apply_filters(DF_CACHE, request.args)
    total_all = int(len(DF_CACHE))
    total_filtered = int(len(filtered))

    if total_filtered == 0:
        kpis = {
            "total_deliveries": 0,
            "total_dataset_records": total_all,
            "avg_delivery_time": 0.0,
            "median_delivery_time": 0.0,
            "avg_rating": 0.0,
            "avg_distance_km": 0.0,
            "fast_sla_pct": 0.0,
            "slow_sla_pct": 0.0,
        }
    else:
        kpis = {
            "total_deliveries": total_filtered,
            "total_dataset_records": total_all,
            "avg_delivery_time": round(float(filtered["time_taken_min"].mean()), 2),
            "median_delivery_time": round(float(filtered["time_taken_min"].median()), 1),
            "avg_rating": round(float(filtered["delivery_person_ratings"].mean()), 2),
            "avg_distance_km": round(float(filtered["delivery_distance_km"].mean()), 2),
            "fast_sla_pct": round(
                float((filtered["time_taken_min"] <= 20).mean() * 100), 1
            ),
            "slow_sla_pct": round(
                float((filtered["time_taken_min"] > 30).mean() * 100), 1
            ),
        }

    # City hub top 12 by order volume, sorted by avg delivery time
    hub_grp = (
        filtered.groupby("city_hub")["time_taken_min"]
        .agg(avg_time="mean", counts="count")
        .round(2)
        .sort_values("counts", ascending=False)
        .head(12)
        .sort_values("avg_time", ascending=False)
    )
    city_hub_perf = {
        "labels": [str(i) for i in hub_grp.index],
        "avg_time": [float(v) for v in hub_grp["avg_time"].tolist()],
        "counts": [int(v) for v in hub_grp["counts"].tolist()],
    }

    # Sample records table (top 12 rows)
    preview_cols = [
        "order_id",
        "city",
        "city_hub",
        "weather_conditions",
        "road_traffic_density",
        "type_of_vehicle",
        "type_of_order",
        "delivery_person_ratings",
        "delivery_distance_km",
        "multiple_deliveries",
        "time_taken_min",
    ]
    sample_records = filtered[preview_cols].head(12).to_dict(orient="records")

    payload = {
        "kpis": kpis,
        "city_performance": _aggregate_group(filtered, "city"),
        "city_hub_performance": city_hub_perf,
        "weather_impact": _aggregate_group(filtered, "weather_conditions"),
        "traffic_impact": _aggregate_group(
            filtered, "road_traffic_density", order=["Jam", "High", "Medium", "Low"]
        ),
        "vehicle_performance": _aggregate_group(filtered, "type_of_vehicle"),
        "vehicle_condition": _aggregate_group(
            filtered,
            "vehicle_condition_label",
            order=["Poor (0)", "Fair (1)", "Good (2)", "Excellent (3)"],
        ),
        "order_type_analysis": _aggregate_group(filtered, "type_of_order"),
        "multiple_deliveries": _aggregate_group(
            filtered.assign(multi_label=filtered["multiple_deliveries"].astype(str)),
            "multi_label",
            order=["0", "1", "2", "3"],
        ),
        "delivery_time_distribution": _compute_distribution(filtered),
        "sample_records": sample_records,
    }
    return jsonify(payload)


if __name__ == "__main__":
    print("Starting Restaurant Delivery Analytics API & Dashboard at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
