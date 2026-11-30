from typing import Any, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

TARGET_COL = "charges"
NUMERIC_COLS = ["age", "bmi", "children"]
CATEGORICAL_COLS = ["sex", "smoker", "region"]
RAW_FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def _clean_categorical_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def fit_preprocessor(train_df: pd.DataFrame) -> dict[str, Any]:
    missing_cols = [c for c in RAW_FEATURE_COLS if c not in train_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in training data: {missing_cols}")

    work = train_df[RAW_FEATURE_COLS].copy()
    numeric_medians: dict[str, float] = {}
    for col in NUMERIC_COLS:
        col_vals = pd.to_numeric(work[col], errors="coerce")
        median_val = float(col_vals.median())
        numeric_medians[col] = median_val
        work[col] = col_vals.fillna(median_val).astype(np.float64)

    categorical_modes: dict[str, str] = {}
    for col in CATEGORICAL_COLS:
        non_null = work[col].dropna()
        cleaned_non_null = _clean_categorical_series(non_null)
        mode_val = str(cleaned_non_null.mode().iloc[0])
        categorical_modes[col] = mode_val
        filled = work[col].fillna(mode_val)
        work[col] = _clean_categorical_series(filled)

    ohe = OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float64,
    )
    ohe.fit(work[CATEGORICAL_COLS])

    encoded_cat_names = ohe.get_feature_names_out(CATEGORICAL_COLS).tolist()
    feature_names = list(NUMERIC_COLS) + encoded_cat_names
    categories = {
        col: [str(v) for v in cats]
        for col, cats in zip(CATEGORICAL_COLS, ohe.categories_)
    }

    return {
        "numeric_cols": list(NUMERIC_COLS),
        "categorical_cols": list(CATEGORICAL_COLS),
        "raw_feature_cols": list(RAW_FEATURE_COLS),
        "target_col": TARGET_COL,
        "numeric_medians": numeric_medians,
        "categorical_modes": categorical_modes,
        "onehot_encoder": ohe,
        "feature_names": feature_names,
        "categories": categories,
    }


def transform_features(
    input_data: Union[pd.DataFrame, dict[str, Any]],
    encoders_bundle: dict[str, Any],
) -> np.ndarray:
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        raise TypeError("input_data must be a pandas DataFrame or a dict.")

    raw_cols = encoders_bundle["raw_feature_cols"]
    missing_cols = [c for c in raw_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")

    numeric_cols = encoders_bundle["numeric_cols"]
    categorical_cols = encoders_bundle["categorical_cols"]
    numeric_medians = encoders_bundle["numeric_medians"]
    categorical_modes = encoders_bundle["categorical_modes"]
    ohe = encoders_bundle["onehot_encoder"]

    work = df[raw_cols].copy()
    for col in numeric_cols:
        col_vals = pd.to_numeric(work[col], errors="coerce")
        work[col] = col_vals.fillna(numeric_medians[col]).astype(np.float64)

    for col in categorical_cols:
        filled = work[col].fillna(categorical_modes[col])
        work[col] = _clean_categorical_series(filled)

    num_arr = work[numeric_cols].to_numpy(dtype=np.float64)
    cat_arr = np.asarray(ohe.transform(work[categorical_cols]), dtype=np.float64)
    return np.hstack([num_arr, cat_arr]).astype(np.float64)


def encode_dataframe_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    eda_df = df[RAW_FEATURE_COLS + [TARGET_COL]].copy()
    for col in CATEGORICAL_COLS:
        eda_df[col] = _clean_categorical_series(eda_df[col])
    encoded = pd.get_dummies(
        eda_df, columns=CATEGORICAL_COLS, drop_first=True, dtype=np.float64
    )
    ordered_cols = [c for c in encoded.columns if c != TARGET_COL] + [TARGET_COL]
    return encoded[ordered_cols]
