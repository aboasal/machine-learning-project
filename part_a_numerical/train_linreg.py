from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if __package__:
    from .num_preprocess import (
        NUMERIC_COLS,
        RAW_FEATURE_COLS,
        TARGET_COL,
        encode_dataframe_for_eda,
        fit_preprocessor,
        transform_features,
    )
else:
    _PART_A_DIR = Path(__file__).resolve().parent
    if str(_PART_A_DIR) not in sys.path:
        sys.path.insert(0, str(_PART_A_DIR))
    from num_preprocess import (
        NUMERIC_COLS,
        RAW_FEATURE_COLS,
        TARGET_COL,
        encode_dataframe_for_eda,
        fit_preprocessor,
        transform_features,
    )

RANDOM_STATE = 42

PART_A_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PART_A_DIR.parent
DATA_PATH = PART_A_DIR / "insurance.csv"
SPLITS_PATH = PART_A_DIR / "insurance_splits.npz"
HIST_PLOT_PATH = PART_A_DIR / "eda_histograms.png"
CORR_PLOT_PATH = PART_A_DIR / "eda_correlation.png"
PRED_ACTUAL_PATH = PART_A_DIR / "pred_vs_actual_linreg.png"
MODELS_DIR = PROJECT_ROOT / "models"


def load_and_run_eda(
    data_path: Path = DATA_PATH,
    hist_path: Path = HIST_PLOT_PATH,
    corr_path: Path = CORR_PLOT_PATH,
) -> tuple[pd.DataFrame, dict]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {data_path}")

    df = pd.read_csv(data_path)
    raw_rows, raw_cols = df.shape
    missing_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(sum(missing_per_col.values()))
    dup_count = int(df.duplicated().sum())

    print("=== Part A: Medical Insurance Dataset Inspection & EDA ===")
    print(f"Dataset path   : {data_path}")
    print(f"Raw shape      : {raw_rows} rows x {raw_cols} columns")
    print("Columns & dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"  - {col:<10s}: {dtype}")
    print(f"Missing values : {missing_per_col}")
    if total_missing == 0:
        print("Missing check  : 0 missing values found; no imputation needed")
    print(f"Duplicate rows : {dup_count}")
    print("\nSummary Statistics (df.describe(include='all')):")
    with pd.option_context("display.max_columns", None, "display.width", 120):
        print(df.describe(include="all"))

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    plot_cols = list(NUMERIC_COLS) + [TARGET_COL]
    for ax, col in zip(axes.ravel(), plot_cols):
        ax.hist(df[col], bins=25, color="#2b6cb0", edgecolor="black", alpha=0.85)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle(
        "Medical Insurance Dataset — Numerical & Target Distributions", fontsize=13
    )
    fig.tight_layout()
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)

    eda_encoded = encode_dataframe_for_eda(df)
    corr_matrix = eda_encoded.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0.0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Encoded Features & Charges)")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(corr_path, dpi=150)
    plt.close(fig)

    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(
            f"\nDeduplication  : dropped {dup_count} exact duplicate row(s) "
            f"({raw_rows} -> {len(df)} rows)"
        )
    else:
        print(f"\nDeduplication  : 0 duplicate rows ({len(df)} rows kept)")

    print(f"Saved EDA histograms : {hist_path}")
    print(f"Saved EDA correlation: {corr_path}")

    target_corr = {
        k: round(float(v), 4)
        for k, v in corr_matrix[TARGET_COL]
        .drop(labels=[TARGET_COL])
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .items()
    }
    stats = {
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "clean_rows": int(len(df)),
        "total_missing": total_missing,
        "duplicate_rows": dup_count,
        "target_correlations": target_corr,
        "hist_path": hist_path,
        "corr_path": corr_path,
    }
    return df, stats


def split_preprocess_and_scale(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, np.ndarray], StandardScaler, dict]:
    X_df = df[RAW_FEATURE_COLS].copy()
    y = df[TARGET_COL].to_numpy(dtype=np.float64)

    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        X_df, y, test_size=0.30, random_state=random_state
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, random_state=random_state
    )

    encoders_bundle = fit_preprocessor(X_train_df)
    X_train_raw = transform_features(X_train_df, encoders_bundle)
    X_val_raw = transform_features(X_val_df, encoders_bundle)
    X_test_raw = transform_features(X_test_df, encoders_bundle)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_val_scaled = scaler.transform(X_val_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    feature_names = np.asarray(encoders_bundle["feature_names"])
    total = len(y)
    print("\n=== Leak-Free Preprocessing, 70/15/15 Split & Scaling ===")
    print(
        f"Train : {len(y_train):4d} ({len(y_train) / total * 100:.2f}%)\n"
        f"Val   : {len(y_val):4d} ({len(y_val) / total * 100:.2f}%)\n"
        f"Test  : {len(y_test):4d} ({len(y_test) / total * 100:.2f}%)"
    )
    print(f"Encoded features ({len(feature_names)}): {feature_names.tolist()}")

    max_abs_mean = float(np.max(np.abs(X_train_scaled.mean(axis=0))))
    avg_train_std = float(X_train_scaled.std(axis=0).mean())
    print(
        f"Zero-leakage check : scaler.n_samples_seen_={int(scaler.n_samples_seen_)} "
        f"(train={len(X_train_raw)}), max|train_mean|={max_abs_mean:.2e}, "
        f"avg_train_std={avg_train_std:.6f}"
    )

    splits = {
        "X_train_scaled": X_train_scaled.astype(np.float64),
        "X_val_scaled": X_val_scaled.astype(np.float64),
        "X_test_scaled": X_test_scaled.astype(np.float64),
        "X_train_raw": X_train_raw.astype(np.float64),
        "X_val_raw": X_val_raw.astype(np.float64),
        "X_test_raw": X_test_raw.astype(np.float64),
        "y_train": y_train.astype(np.float64),
        "y_val": y_val.astype(np.float64),
        "y_test": y_test.astype(np.float64),
        "feature_names": feature_names,
    }
    return splits, scaler, encoders_bundle


def save_splits(
    splits: dict[str, np.ndarray],
    output_path: Path = SPLITS_PATH,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **splits)
    size_kb = output_path.stat().st_size / 1024.0
    print(f"\nSaved splits archive: {output_path} ({size_kb:.2f} KB)")
    return output_path


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_tune_linreg(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
) -> tuple[LinearRegression, bool, dict[str, float], list[dict]]:
    candidates = [True, False]
    results: list[dict] = []
    best_model = None
    best_fit_intercept = True
    best_val_metrics: dict[str, float] = {}
    best_val_rmse = float("inf")

    for fit_intercept in candidates:
        model = LinearRegression(fit_intercept=fit_intercept)
        model.fit(X_train_scaled, y_train)
        val_pred = model.predict(X_val_scaled)
        val_metrics = compute_regression_metrics(y_val, val_pred)
        results.append({"fit_intercept": fit_intercept, **val_metrics})
        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_fit_intercept = fit_intercept
            best_model = model
            best_val_metrics = val_metrics

    print("\n=== Linear Regression Validation Tuning ===")
    print(
        f"{'fit_intercept':>13s} | {'Val MAE':>10s} | {'Val RMSE':>10s} | "
        f"{'Val R2':>8s} | Selected"
    )
    print("-" * 62)
    for row in results:
        marker = "  <-- best" if row["fit_intercept"] == best_fit_intercept else ""
        print(
            f"{str(row['fit_intercept']):>13s} | {row['mae']:10.2f} | "
            f"{row['rmse']:10.2f} | {row['r2']:8.4f} |{marker}"
        )
    print(
        f"Selected fit_intercept={best_fit_intercept} | "
        f"Val MAE={best_val_metrics['mae']:.2f}, Val RMSE={best_val_metrics['rmse']:.2f}, "
        f"Val R2={best_val_metrics['r2']:.4f}"
    )

    return best_model, best_fit_intercept, best_val_metrics, results


def evaluate_and_plot_test(
    best_model: LinearRegression,
    best_fit_intercept: bool,
    X_test_scaled: np.ndarray,
    y_test: np.ndarray,
    feature_names: np.ndarray,
    plot_path: Path = PRED_ACTUAL_PATH,
) -> dict:
    y_pred = best_model.predict(X_test_scaled)
    test_metrics = compute_regression_metrics(y_test, y_pred)

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.scatter(
        y_test,
        y_pred,
        alpha=0.7,
        edgecolors="white",
        linewidth=0.5,
        color="#2b6cb0",
        label="Test Samples",
    )
    min_val = float(min(np.min(y_test), np.min(y_pred)))
    max_val = float(max(np.max(y_test), np.max(y_pred)))
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        color="#e53e3e",
        linewidth=2.0,
        label="Ideal (y = x)",
    )
    ax.set_title("Linear Regression: Predicted vs. Actual Charges (Test Set)")
    ax.set_xlabel("Actual Charges")
    ax.set_ylabel("Predicted Charges")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    metrics_box = (
        f"MAE  = ${test_metrics['mae']:,.2f}\n"
        f"RMSE = ${test_metrics['rmse']:,.2f}\n"
        f"R^2  = {test_metrics['r2']:.4f}"
    )
    ax.text(
        0.96,
        0.06,
        metrics_box,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9},
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    coef_pairs = sorted(
        zip(feature_names.tolist(), best_model.coef_.tolist()),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    print("\n=== Final Test Set Evaluation (Single Evaluation) ===")
    print(f"Model      : LinearRegression(fit_intercept={best_fit_intercept})")
    print(f"Test MAE   : {test_metrics['mae']:.4f}")
    print(f"Test RMSE  : {test_metrics['rmse']:.4f}")
    print(f"Test R^2   : {test_metrics['r2']:.4f}")
    print(f"Intercept  : {float(best_model.intercept_):.4f}")
    print("Standardized feature coefficients (sorted by |coef|):")
    for fname, coef_val in coef_pairs:
        print(f"  - {fname:<18s}: {coef_val:10.4f}")
    print(f"Saved Predicted vs Actual plot: {plot_path}")

    return {
        "test_metrics": test_metrics,
        "coef_pairs": coef_pairs,
        "plot_path": plot_path,
    }


def export_models(
    best_model: LinearRegression,
    scaler: StandardScaler,
    encoders_bundle: dict,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "num_linreg.joblib"
    scaler_path = models_dir / "num_scaler.joblib"
    encoders_path = models_dir / "num_encoders.joblib"

    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(encoders_bundle, encoders_path)

    exported = {
        "model": model_path,
        "scaler": scaler_path,
        "encoders": encoders_path,
    }
    print("\n=== Exported Model Artifacts ===")
    for label, path in exported.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"  - {label:<8s}: {path} ({size_kb:.2f} KB)")
    return exported


def print_report_summary(
    stats: dict,
    splits: dict[str, np.ndarray],
    best_fit_intercept: bool,
    val_metrics: dict[str, float],
    eval_results: dict,
    exported_paths: dict[str, Path],
) -> None:
    test_m = eval_results["test_metrics"]
    print("\n=== Part A Report-Ready Summary (Amr Ashour) ===")
    print(
        f"Dataset      : Medical Insurance ({stats['raw_rows']} raw rows, "
        f"{stats['clean_rows']} after dedup, {stats['total_missing']} missing)"
    )
    print(
        f"Splits       : train={len(splits['y_train'])}, val={len(splits['y_val'])}, "
        f"test={len(splits['y_test'])} (70/15/15, random_state={RANDOM_STATE})"
    )
    print(
        f"Features     : {len(splits['feature_names'])} encoded features "
        f"({splits['feature_names'].tolist()}) + StandardScaler (train-only)"
    )
    print(
        f"Val metrics  : fit_intercept={best_fit_intercept}, "
        f"MAE={val_metrics['mae']:.2f}, RMSE={val_metrics['rmse']:.2f}, R^2={val_metrics['r2']:.4f}"
    )
    print(
        f"Test metrics : MAE={test_m['mae']:.2f}, RMSE={test_m['rmse']:.2f}, "
        f"R^2={test_m['r2']:.4f}"
    )
    print(
        "Plots        : "
        + ", ".join(
            [
                str(stats["hist_path"]),
                str(stats["corr_path"]),
                str(eval_results["plot_path"]),
            ]
        )
    )
    print("Exports      : " + ", ".join(str(p) for p in exported_paths.values()))


def main() -> None:
    df, stats = load_and_run_eda()
    splits, scaler, encoders_bundle = split_preprocess_and_scale(df)
    save_splits(splits)
    best_model, best_fit_intercept, val_metrics, _ = train_and_tune_linreg(
        splits["X_train_scaled"],
        splits["y_train"],
        splits["X_val_scaled"],
        splits["y_val"],
    )
    eval_results = evaluate_and_plot_test(
        best_model,
        best_fit_intercept,
        splits["X_test_scaled"],
        splits["y_test"],
        splits["feature_names"],
    )
    exported_paths = export_models(
        best_model,
        scaler,
        encoders_bundle,
    )
    print_report_summary(
        stats,
        splits,
        best_fit_intercept,
        val_metrics,
        eval_results,
        exported_paths,
    )


if __name__ == "__main__":
    main()
