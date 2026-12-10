"""Data loading and initial inspection utilities for Restaurant Delivery Analysis."""

from pathlib import Path
from typing import Any
import pandas as pd


DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def load_raw_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load a raw CSV dataset from disk into a pandas DataFrame.

    Args:
        file_path: Path to the input CSV file.

    Returns:
        Loaded raw DataFrame.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path)


def inspect_dataset(df: pd.DataFrame, name: str = "Dataset") -> dict[str, Any]:
    """Inspect dataset shape, columns, dtypes, hidden nulls, duplicates, and formats.

    Args:
        df: Raw DataFrame to inspect.
        name: Label used in printed diagnostic output.

    Returns:
        Dictionary summarizing inspection metrics.
    """
    string_null_tokens = {"NaN", "nan", "None", "null", "", "conditions NaN"}
    hidden_nulls: dict[str, int] = {}
    trailing_ws_cols: list[str] = []

    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            raw_str = df[col].astype(str)
            stripped = raw_str.str.strip()
            if (raw_str != stripped).any():
                trailing_ws_cols.append(col)
            token_count = int(stripped.isin(string_null_tokens).sum())
            if token_count > 0:
                hidden_nulls[col] = token_count

    summary = {
        "name": name,
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "standard_nulls": df.isnull().sum().to_dict(),
        "hidden_string_nulls": hidden_nulls,
        "duplicate_rows": int(df.duplicated().sum()),
        "trailing_whitespace_columns": trailing_ws_cols,
    }

    print(f"\n=== Initial Inspection: {name} ===")
    print(f"Shape: {summary['shape'][0]} rows x {summary['shape'][1]} columns")
    print(f"Duplicate rows: {summary['duplicate_rows']}")
    print("Columns & Raw Dtypes:")
    for col, dtype in summary["dtypes"].items():
        print(f"  - {col}: {dtype}")
    print("Hidden string-encoded missing values:", hidden_nulls)
    print("Columns with trailing whitespace:", trailing_ws_cols)
    print("\nFirst 10 rows:")
    print(df.head(10).to_string())

    return summary
