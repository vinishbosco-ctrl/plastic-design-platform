"""
feature_pipeline.py
--------------------
Dynamic descriptor-aware feature pipeline.

Automatically:
  - Reads CSV with or without headers
  - Detects descriptor names from headers
  - Matches descriptors by name to the registry
  - Handles reordered, extra, or missing columns
  - Imputes missing descriptors
  - Aligns any dataset to what a given model expects
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .descriptor_registry import DESCRIPTOR_REGISTRY, resolve_aliases

import joblib


def load_descriptor_csv(
    csv_path: str | Path,
    sep: str = ";",
    has_header: bool = False,
    label_col: int | None = -1,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """
    Load a CSV of molecular descriptors.

    Returns:
      - df with named columns
      - y array (labels) or None
    """
    df = pd.read_csv(csv_path, sep=sep, header=0 if has_header else None)

    if not has_header:
        # Try to detect if first row looks like a header
        first_row = df.iloc[0].astype(str)
        if all(not is_numeric(v) for v in first_row):
            # First row is a header
            df.columns = first_row.values
            df = df.iloc[1:].reset_index(drop=True)

    y = None
    if label_col == -1:
        y = df.iloc[:, -1].values
        df = df.iloc[:, :-1]
    elif label_col is not None and label_col >= 0:
        y = df.iloc[:, label_col].values
        df = df.drop(df.columns[label_col], axis=1)
    elif label_col == -2:
        pass  # no labels

    # Convert all to numeric
    df = df.apply(pd.to_numeric, errors="coerce")

    # Name unnamed columns using descriptor registry map
    if df.columns.dtype == "int64" or all(isinstance(c, int) for c in df.columns):
        from .descriptor_registry import QSAR_POSITION_MAP
        col_names = []
        seen = {}
        for i in range(len(df.columns)):
            qsar_name = QSAR_POSITION_MAP.get(i)
            if qsar_name:
                if qsar_name in seen:
                    seen[qsar_name] += 1
                    col_names.append(f"{qsar_name}_{seen[qsar_name]}")
                else:
                    seen[qsar_name] = 0
                    col_names.append(qsar_name)
            else:
                col_names.append(f"desc_{i}")
        df.columns = col_names

    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns: {list(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}")
    return df, y


def is_numeric(val: str) -> bool:
    try:
        float(val)
        return True
    except (ValueError, TypeError):
        return False


class DescriptorAligner:
    """
    Aligns any incoming descriptor set to what a model expects.
    Handles:
      - Missing columns → impute
      - Extra columns  → ignore (or select)
      - Reordered cols → reorder to match reference
      - Named or positional
    """

    def __init__(self):
        self.expected_columns_ = []
        self.column_aliases_ = {}
        self.imputer_ = SimpleImputer(strategy="mean")
        self.scaler_ = StandardScaler()
        self.fitted_ = False
        self._impute_values = None

    def fit(self, df: pd.DataFrame):
        """
        Fit the aligner on a training DataFrame.
        Stores expected column names and learns imputation values.
        """
        df = df.copy()

        # Resolve column names to canonical form
        name_map = resolve_aliases(list(df.columns))
        df.rename(columns=name_map, inplace=True)

        self.expected_columns_ = list(df.columns)
        self.column_aliases_ = name_map

        # Fit imputer and scaler on numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        self.imputer_.fit(numeric_df)
        self._impute_values = dict(zip(numeric_df.columns, self.imputer_.statistics_))
        self.scaler_.fit(numeric_df)
        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame, return_names: bool = False) -> np.ndarray | tuple[np.ndarray, list[str]]:
        """
        Align a DataFrame to the expected columns.
        Returns numpy array (or tuple with column names).
        """
        if not self.fitted_:
            raise RuntimeError("DescriptorAligner not fitted. Call fit() first.")

        df = df.copy()

        # Resolve names
        name_map = resolve_aliases(list(df.columns))
        df.rename(columns=name_map, inplace=True)

        # Build output aligned to expected columns
        aligned = pd.DataFrame(index=df.index)
        for col in self.expected_columns_:
            if col in df.columns:
                aligned[col] = df[col].astype(float)
            else:
                # Missing column — impute
                if col in self._impute_values:
                    aligned[col] = self._impute_values[col]
                else:
                    aligned[col] = 0.0

        # Fill any remaining NaN
        aligned = aligned.fillna(0.0)

        result = self.scaler_.transform(aligned.values.astype(np.float64))
        if return_names:
            return result, self.expected_columns_
        return result

    def fit_transform(self, df: pd.DataFrame, return_names: bool = False):
        self.fit(df)
        return self.transform(df, return_names=return_names)

    def restrict_to_features(self, feature_subset: list[str]):
        """Restrict aligner to only use a subset of features (e.g., after feature selection)."""
        self.expected_columns_ = [c for c in self.expected_columns_ if c in feature_subset]
        if self._impute_values:
            self._impute_values = {k: v for k, v in self._impute_values.items() if k in self.expected_columns_}
        return self

    def get_feature_names(self) -> list[str]:
        return self.expected_columns_

    def save(self, path: str | Path):
        """Save aligner state to disk."""
        path = Path(path) if isinstance(path, str) else path
        impute_dict = {}
        for col, val in self._impute_values.items():
            try:
                impute_dict[str(col)] = float(val)
            except (ValueError, TypeError):
                impute_dict[str(col)] = 0.0
        state = {
            "expected_columns_": list(self.expected_columns_),
            "column_aliases_": {str(k): v for k, v in self.column_aliases_.items()},
            "_impute_values": impute_dict,
            "fitted_": self.fitted_,
        }
        with open(path, "w") as f:
            json.dump(state, f, indent=2)
        joblib.dump(self.imputer_, path.with_suffix(".imputer.pkl"))
        joblib.dump(self.scaler_, path.with_suffix(".scaler.pkl"))

    def load(self, path: str | Path):
        """Load aligner state from disk into this instance."""
        path = Path(path)
        with open(path) as f:
            state = json.load(f)
        self.expected_columns_ = state["expected_columns_"]
        self.column_aliases_ = state.get("column_aliases_", {})
        impute_data = state["_impute_values"]
        if isinstance(impute_data, dict):
            self._impute_values = impute_data
        else:
            self._impute_values = {col: float(v) for col, v in zip(self.expected_columns_, impute_data)}
        self.fitted_ = state["fitted_"]
        self.imputer_ = joblib.load(path.with_suffix(".imputer.pkl"))
        self.scaler_ = joblib.load(path.with_suffix(".scaler.pkl"))
        return self


def auto_detect_descriptor_source(df: pd.DataFrame) -> str:
    """
    Heuristically detect which descriptor source a dataset uses based on column names.
    Returns: 'qsar', 'rdkit', 'mordred', 'padel', 'custom', or 'unknown'
    """
    names = set(str(c).lower() for c in df.columns)

    # QSAR biodegradation dataset indicators
    qsar_indicators = {"spmax_l", "j_dz(e)", "spmax_a", "spposa_b(p)", "mlogp", "nhm", "piPC09"}
    if qsar_indicators & names:
        return "qsar"

    # RDKit indicators
    rdkit_indicators = {"molwt", "mollogp", "numhdonors", "numhacceptors", "tpsa", "fracsp3"}
    if rdkit_indicators & names:
        return "rdkit"

    # Mordred indicators
    mordred_indicators = {"naaro", "naarnh", "naars", "naaro", "sp", "sps", "asp"}
    if mordred_indicators & names:
        return "mordred"

    # PaDEL indicators
    padel_indicators = {"w", "apol", "naar", "spant", "gmut"}
    if padel_indicators & names:
        return "padel"

    return "unknown"


def select_common_descriptors(df_a: pd.DataFrame, df_b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select only columns present in both DataFrames, reordered to match df_a."""
    common = [c for c in df_a.columns if c in df_b.columns]
    return df_a[common], df_b[common]


def check_missing_descriptors(df: pd.DataFrame, required: list[str]) -> list[str]:
    """Return list of required descriptors missing from the DataFrame."""
    name_map = resolve_aliases(list(df.columns))
    resolved_cols = set(name_map.values())
    return [d for d in required if d not in resolved_cols]
