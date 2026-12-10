"""End-to-end Milestone 3 data preprocessing pipeline."""

from pathlib import Path
from typing import Any
import pandas as pd

from data_loading import DEFAULT_DATASET_DIR, inspect_dataset, load_raw_dataset
from data_cleaning import (
    clean_strings_and_nulls,
    convert_data_types,
    handle_anomalies_and_missing,
    standardize_column_names,
)
from data_transformation import transform_features


def validate_cleaned_dataset(df: pd.DataFrame, is_train: bool = True) -> dict[str, Any]:
    """Validate cleaned dataset integrity, null counts, duplicates, and value bounds.

    Args:
        df: Final cleaned and transformed DataFrame.
        is_train: Whether dataset includes target column time_taken_min.

    Returns:
        Validation report dictionary.
    """
    total_nulls = int(df.isnull().sum().sum())
    dup_count = int(df.duplicated().sum())
    checks = {
        "shape": df.shape,
        "total_missing_values": total_nulls,
        "duplicate_rows": dup_count,
        "age_range": (int(df["delivery_person_age"].min()), int(df["delivery_person_age"].max())),
        "rating_range": (
            float(df["delivery_person_ratings"].min()),
            float(df["delivery_person_ratings"].max()),
        ),
        "distance_km_range": (
            float(df["delivery_distance_km"].min()),
            float(df["delivery_distance_km"].max()),
        ),
        "prep_time_min_range": (
            float(df["prep_time_min"].min()),
            float(df["prep_time_min"].max()),
        ),
    }
    if is_train:
        checks["time_taken_min_range"] = (
            int(df["time_taken_min"].min()),
            int(df["time_taken_min"].max()),
        )

    assert total_nulls == 0, f"Expected 0 missing values, found {total_nulls}"
    assert dup_count == 0, f"Expected 0 duplicates, found {dup_count}"
    assert checks["rating_range"][1] <= 5.0, "Ratings exceed 5.0"
    assert checks["age_range"][0] >= 18, "Underage rider remains"
    return checks


def run_preprocessing_pipeline(dataset_dir: Path | None = None, verbose: bool = True) -> dict[str, Any]:
    """Execute the complete loading, cleaning, transformation, validation, and export pipeline.

    Args:
        dataset_dir: Optional directory containing train.csv and test.csv.
        verbose: Whether to print step-by-step diagnostics.

    Returns:
        Dictionary containing cleaned train/test DataFrames, audits, and export paths.
    """
    data_dir = dataset_dir or DEFAULT_DATASET_DIR
    raw_train = load_raw_dataset(data_dir / "train.csv")
    raw_test = load_raw_dataset(data_dir / "test.csv")

    if verbose:
        inspect_dataset(raw_train, "train.csv (Raw)")
        inspect_dataset(raw_test, "test.csv (Raw)")

    # Clean & transform train
    train_std = standardize_column_names(raw_train)
    train_str = clean_strings_and_nulls(train_std)
    train_typed = convert_data_types(train_str)
    train_clean, train_audit = handle_anomalies_and_missing(train_typed)
    train_final = transform_features(train_clean)
    train_validation = validate_cleaned_dataset(train_final, is_train=True)

    # Clean & transform test using train medians to avoid data leakage
    test_std = standardize_column_names(raw_test)
    test_str = clean_strings_and_nulls(test_std)
    test_typed = convert_data_types(test_str)
    test_clean, test_audit = handle_anomalies_and_missing(
        test_typed, reference_medians=train_audit["medians_used"]
    )
    test_final = transform_features(test_clean)
    test_validation = validate_cleaned_dataset(test_final, is_train=False)

    # Export cleaned datasets
    cleaned_train_path = data_dir / "cleaned_train.csv"
    cleaned_test_path = data_dir / "cleaned_test.csv"
    train_final.to_csv(cleaned_train_path, index=False)
    test_final.to_csv(cleaned_test_path, index=False)

    if verbose:
        print("\n=== Cleaning Audit (train.csv) ===")
        for k, v in train_audit.items():
            print(f"  {k}: {v}")
        print("\n=== Validation Summary (cleaned_train.csv) ===")
        for k, v in train_validation.items():
            print(f"  {k}: {v}")
        print("\n=== Validation Summary (cleaned_test.csv) ===")
        for k, v in test_validation.items():
            print(f"  {k}: {v}")
        print("\nCleaned train dtypes:\n", train_final.dtypes)
        print(f"\nExported:\n  - {cleaned_train_path}\n  - {cleaned_test_path}")

    return {
        "train_df": train_final,
        "test_df": test_final,
        "train_audit": train_audit,
        "test_audit": test_audit,
        "train_validation": train_validation,
        "test_validation": test_validation,
        "cleaned_train_path": cleaned_train_path,
        "cleaned_test_path": cleaned_test_path,
    }


if __name__ == "__main__":
    run_preprocessing_pipeline(verbose=True)
