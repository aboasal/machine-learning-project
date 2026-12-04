from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor

if __package__:
    from .num_preprocess import transform_features
else:
    _PART_A_DIR = Path(__file__).resolve().parent
    if str(_PART_A_DIR) not in sys.path:
        sys.path.insert(0, str(_PART_A_DIR))
    from num_preprocess import transform_features

K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31]
WEIGHT_OPTIONS = ["uniform", "distance"]

PART_A_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PART_A_DIR.parent
SPLITS_PATH = PART_A_DIR / "insurance_splits.npz"
TUNING_PLOT_PATH = PART_A_DIR / "knn_tuning_curve.png"
PRED_ACTUAL_PATH = PART_A_DIR / "pred_vs_actual_knn.png"
MODELS_DIR = PROJECT_ROOT / "models"


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def load_handoff_splits(splits_path: Path = SPLITS_PATH) -> dict[str, np.ndarray]:
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing handoff splits file: {splits_path}")

    with np.load(splits_path) as data:
        splits = {k: data[k] for k in data.files}

    print("=== Part A (Amr Adel): Loaded Insurance Handoff Splits ===")
    print(f"Splits path : {splits_path}")
    print(f"Features    : {len(splits['feature_names'])} -> {splits['feature_names'].tolist()}")
    print(
        f"Shapes      : train={splits['X_train_scaled'].shape}, "
        f"val={splits['X_val_scaled'].shape}, test={splits['X_test_scaled'].shape}"
    )
    return splits


def tune_knn_regressor(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    k_values: list[int] = K_VALUES,
    weight_options: list[str] = WEIGHT_OPTIONS,
    tuning_plot_path: Path = TUNING_PLOT_PATH,
) -> tuple[KNeighborsRegressor, dict, dict[str, float], list[dict]]:
    results: list[dict] = []
    best_model = None
    best_cfg: dict = {}
    best_val_metrics: dict[str, float] = {}
    best_val_rmse = float("inf")

    for w in weight_options:
        for k in k_values:
            model = KNeighborsRegressor(n_neighbors=k, weights=w)
            model.fit(X_train_scaled, y_train)
            val_pred = model.predict(X_val_scaled)
            metrics = compute_regression_metrics(y_val, val_pred)
            row = {"k": int(k), "weights": w, **metrics}
            results.append(row)
            if metrics["rmse"] < best_val_rmse:
                best_val_rmse = metrics["rmse"]
                best_model = model
                best_cfg = {"k": int(k), "weights": w}
                best_val_metrics = metrics

    print("\n=== KNN Regressor Validation Tuning (Selection Criterion: Lowest Val RMSE) ===")
    print(
        f"{'k':>4s} | {'weights':>10s} | {'Val MAE':>10s} | "
        f"{'Val RMSE':>10s} | {'Val R2':>8s} | Selected"
    )
    print("-" * 64)
    for r in results:
        is_best = r["k"] == best_cfg["k"] and r["weights"] == best_cfg["weights"]
        marker = "  <-- best" if is_best else ""
        print(
            f"{r['k']:4d} | {r['weights']:>10s} | {r['mae']:10.2f} | "
            f"{r['rmse']:10.2f} | {r['r2']:8.4f} |{marker}"
        )
    print(
        f"Best Config: k={best_cfg['k']}, weights='{best_cfg['weights']}' | "
        f"Val MAE={best_val_metrics['mae']:.2f}, Val RMSE={best_val_metrics['rmse']:.2f}, "
        f"Val R^2={best_val_metrics['r2']:.4f}"
    )

    tuning_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for w, color, style in [("uniform", "#2b6cb0", "-o"), ("distance", "#dd6b20", "--s")]:
        subset = [r for r in results if r["weights"] == w]
        ks = [r["k"] for r in subset]
        rmses = [r["rmse"] for r in subset]
        r2s = [r["r2"] for r in subset]
        axes[0].plot(ks, rmses, style, color=color, linewidth=2, label=f"weights={w}")
        axes[1].plot(ks, r2s, style, color=color, linewidth=2, label=f"weights={w}")

    axes[0].scatter(
        [best_cfg["k"]],
        [best_val_metrics["rmse"]],
        s=130,
        facecolors="none",
        edgecolors="#e53e3e",
        linewidth=2.2,
        zorder=5,
        label=f"Best (k={best_cfg['k']}, {best_cfg['weights']})",
    )
    axes[1].scatter(
        [best_cfg["k"]],
        [best_val_metrics["r2"]],
        s=130,
        facecolors="none",
        edgecolors="#e53e3e",
        linewidth=2.2,
        zorder=5,
        label=f"Best (k={best_cfg['k']}, {best_cfg['weights']})",
    )
    axes[0].set_title("Validation RMSE vs. k")
    axes[0].set_xlabel("Number of Neighbors (k)")
    axes[0].set_ylabel("Validation RMSE")
    axes[0].set_xticks(k_values)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="best")

    axes[1].set_title("Validation R^2 vs. k")
    axes[1].set_xlabel("Number of Neighbors (k)")
    axes[1].set_ylabel("Validation R^2")
    axes[1].set_xticks(k_values)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="best")

    fig.suptitle("KNN Regressor Hyperparameter Tuning (Validation Set)", fontsize=12)
    fig.tight_layout()
    fig.savefig(tuning_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved tuning curve plot: {tuning_plot_path}")

    return best_model, best_cfg, best_val_metrics, results


def evaluate_and_compare_test(
    best_knn: KNeighborsRegressor,
    best_cfg: dict,
    splits: dict[str, np.ndarray],
    plot_path: Path = PRED_ACTUAL_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict:
    X_test_scaled = splits["X_test_scaled"]
    X_test_raw = splits["X_test_raw"]
    y_test = splits["y_test"]
    feature_names = splits["feature_names"].tolist()

    knn_pred = best_knn.predict(X_test_scaled)
    knn_metrics = compute_regression_metrics(y_test, knn_pred)

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.scatter(
        y_test,
        knn_pred,
        alpha=0.7,
        edgecolors="white",
        linewidth=0.5,
        color="#2f855a",
        label="Test Samples",
    )
    min_val = float(min(np.min(y_test), np.min(knn_pred)))
    max_val = float(max(np.max(y_test), np.max(knn_pred)))
    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        linestyle="--",
        color="#e53e3e",
        linewidth=2.0,
        label="Ideal (y = x)",
    )
    ax.set_title(
        f"KNN Regressor (k={best_cfg['k']}, {best_cfg['weights']}): Predicted vs. Actual Charges"
    )
    ax.set_xlabel("Actual Charges")
    ax.set_ylabel("Predicted Charges")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    metrics_box = (
        f"MAE  = ${knn_metrics['mae']:,.2f}\n"
        f"RMSE = ${knn_metrics['rmse']:,.2f}\n"
        f"R^2  = {knn_metrics['r2']:.4f}"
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
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Final Test Set Evaluation (Single Evaluation) ===")
    print(f"Model      : KNeighborsRegressor(n_neighbors={best_cfg['k']}, weights='{best_cfg['weights']}')")
    print(f"Test MAE   : {knn_metrics['mae']:.4f}")
    print(f"Test RMSE  : {knn_metrics['rmse']:.4f}")
    print(f"Test R^2   : {knn_metrics['r2']:.4f}")
    print(f"Saved Predicted vs Actual plot: {plot_path}")

    abs_err = np.abs(y_test - knn_pred)
    smoker_idx = feature_names.index("smoker_yes")
    smoker_mask = X_test_raw[:, smoker_idx] == 1.0
    print("\n=== Residual Analysis (Test Set) ===")
    print(
        f"Smokers (n={int(smoker_mask.sum())})     : "
        f"MAE=${float(abs_err[smoker_mask].mean()):,.2f}, "
        f"RMSE=${float(root_mean_squared_error(y_test[smoker_mask], knn_pred[smoker_mask])):,.2f}"
    )
    print(
        f"Non-Smokers (n={int((~smoker_mask).sum())}) : "
        f"MAE=${float(abs_err[~smoker_mask].mean()):,.2f}, "
        f"RMSE=${float(root_mean_squared_error(y_test[~smoker_mask], knn_pred[~smoker_mask])):,.2f}"
    )
    top_err_indices = np.argsort(abs_err)[::-1][:5]
    print("Top 5 Largest Test Residuals:")
    for idx in top_err_indices:
        age_val = int(X_test_raw[idx, feature_names.index("age")])
        bmi_val = float(X_test_raw[idx, feature_names.index("bmi")])
        smk_val = "yes" if X_test_raw[idx, smoker_idx] == 1.0 else "no"
        print(
            f"  - age={age_val}, bmi={bmi_val:.1f}, smoker={smk_val:<3s} | "
            f"Actual=${y_test[idx]:,.2f}, Pred=${knn_pred[idx]:,.2f}, AbsErr=${abs_err[idx]:,.2f}"
        )

    linreg_path = models_dir / "num_linreg.joblib"
    if not linreg_path.is_file():
        raise FileNotFoundError(f"Missing Amr Ashour's LinearRegression model: {linreg_path}")
    linreg_model = joblib.load(linreg_path)
    lr_metrics = compute_regression_metrics(y_test, linreg_model.predict(X_test_scaled))

    print("\n=== Part A Model Comparison (Same Test Set, N=201) ===")
    print(f"{'Model':<22s} | {'Test MAE':>10s} | {'Test RMSE':>11s} | {'Test R^2':>9s}")
    print("-" * 60)
    print(
        f"{'Linear Regression':<22s} | {lr_metrics['mae']:10.2f} | "
        f"{lr_metrics['rmse']:11.2f} | {lr_metrics['r2']:9.4f}"
    )
    print(
        f"{'KNN Regressor':<22s} | {knn_metrics['mae']:10.2f} | "
        f"{knn_metrics['rmse']:11.2f} | {knn_metrics['r2']:9.4f}"
    )

    return {
        "knn_metrics": knn_metrics,
        "lr_metrics": lr_metrics,
        "plot_path": plot_path,
    }


def export_and_smoke_test(
    best_knn: KNeighborsRegressor,
    models_dir: Path = MODELS_DIR,
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    knn_path = models_dir / "num_knn.joblib"
    joblib.dump(best_knn, knn_path)
    print(f"\nExported KNN Regressor model: {knn_path} ({knn_path.stat().st_size / 1024.0:.2f} KB)")

    required = [
        models_dir / "num_linreg.joblib",
        knn_path,
        models_dir / "num_scaler.joblib",
        models_dir / "num_encoders.joblib",
    ]
    for p in required:
        if not p.is_file():
            raise FileNotFoundError(f"Missing Part A GUI artifact: {p}")

    linreg = joblib.load(required[0])
    knn = joblib.load(required[1])
    scaler = joblib.load(required[2])
    encoders = joblib.load(required[3])

    sample_inputs = [
        {"age": 28, "sex": "female", "bmi": 26.2, "children": 0, "smoker": "no", "region": "northwest"},
        {"age": 48, "sex": "male", "bmi": 34.5, "children": 2, "smoker": "yes", "region": "southeast"},
    ]
    print("\n=== Part A GUI Artifact Smoke Test ===")
    for row in sample_inputs:
        raw_vec = transform_features(row, encoders)
        scaled_vec = scaler.transform(raw_vec)
        lr_val = float(linreg.predict(scaled_vec)[0])
        knn_val = float(knn.predict(scaled_vec)[0])
        print(
            f"  [age={row['age']}, smoker={row['smoker']:<3s}, bmi={row['bmi']}] "
            f"LinReg=${lr_val:,.2f}, KNN=${knn_val:,.2f}"
        )
    return knn_path


def main() -> None:
    splits = load_handoff_splits()
    best_knn, best_cfg, best_val_metrics, _ = tune_knn_regressor(
        splits["X_train_scaled"],
        splits["y_train"],
        splits["X_val_scaled"],
        splits["y_val"],
    )
    eval_res = evaluate_and_compare_test(best_knn, best_cfg, splits)
    knn_path = export_and_smoke_test(best_knn)

    knn_m = eval_res["knn_metrics"]
    lr_m = eval_res["lr_metrics"]
    print("\n=== Part A Report-Ready Summary (Amr Adel) ===")
    print(
        f"Splits       : train={len(splits['y_train'])}, val={len(splits['y_val'])}, "
        f"test={len(splits['y_test'])}, features={splits['X_train_scaled'].shape[1]}"
    )
    print(
        f"Best KNN     : k={best_cfg['k']}, weights='{best_cfg['weights']}' "
        f"(val_mae={best_val_metrics['mae']:.2f}, val_rmse={best_val_metrics['rmse']:.2f}, "
        f"val_r2={best_val_metrics['r2']:.4f})"
    )
    print(
        f"Test KNN     : MAE={knn_m['mae']:.2f}, RMSE={knn_m['rmse']:.2f}, R^2={knn_m['r2']:.4f}"
    )
    print(
        f"vs LinReg    : LinReg RMSE={lr_m['rmse']:.2f} (R^2={lr_m['r2']:.4f}) "
        f"vs KNN RMSE={knn_m['rmse']:.2f} (R^2={knn_m['r2']:.4f})"
    )
    print(f"Exported     : {knn_path}")


if __name__ == "__main__":
    main()
