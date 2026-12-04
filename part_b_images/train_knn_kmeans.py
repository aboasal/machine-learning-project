from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    silhouette_score,
)
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31]
WEIGHT_OPTIONS = ["uniform", "distance"]
METRIC_OPTIONS = ["euclidean", "manhattan"]
KMEANS_K_SCAN = [3, 4, 5, 6, 7]

PART_B_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PART_B_DIR.parent
SPLITS_PATH = PART_B_DIR / "flowers_splits.npz"
KNN_TUNING_PLOT_PATH = PART_B_DIR / "knn_tuning_curve.png"
KNN_CM_PLOT_PATH = PART_B_DIR / "knn_confusion_matrix.png"
KMEANS_CM_PLOT_PATH = PART_B_DIR / "kmeans_confusion_matrix.png"
MODELS_DIR = PROJECT_ROOT / "models"


def load_handoff_splits(splits_path: Path = SPLITS_PATH) -> dict[str, np.ndarray]:
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing handoff splits file: {splits_path}")

    with np.load(splits_path) as data:
        splits = {k: data[k] for k in data.files}

    classes = [str(c) for c in splits["classes"]]
    print("=== Part B (Abdelrahman): Loaded Flowers Handoff Splits ===")
    print(f"Splits path : {splits_path}")
    print(f"Classes ({len(classes)}): {classes}")
    print(
        f"Shapes      : train={splits['X_train_scaled'].shape}, "
        f"val={splits['X_val_scaled'].shape}, test={splits['X_test_scaled'].shape}"
    )
    return splits


def _plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    title: str,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _top_confused_pairs(
    cm: np.ndarray,
    classes: list[str],
) -> list[tuple[int, str, str, float]]:
    pairs = []
    for i, true_name in enumerate(classes):
        row_total = int(cm[i].sum())
        for j, pred_name in enumerate(classes):
            if i != j and cm[i, j] > 0:
                pct = float(cm[i, j]) / float(row_total) * 100.0 if row_total > 0 else 0.0
                pairs.append((int(cm[i, j]), true_name, pred_name, pct))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs


def tune_knn_classifier(
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    k_values: list[int] = K_VALUES,
    weight_options: list[str] = WEIGHT_OPTIONS,
    metric_options: list[str] = METRIC_OPTIONS,
    tuning_plot_path: Path = KNN_TUNING_PLOT_PATH,
) -> tuple[KNeighborsClassifier, dict, float, list[dict]]:
    results: list[dict] = []
    best_model = None
    best_cfg: dict = {}
    best_val_acc = -1.0

    for metric in metric_options:
        for weights in weight_options:
            for k in k_values:
                model = KNeighborsClassifier(
                    n_neighbors=k,
                    weights=weights,
                    metric=metric,
                )
                model.fit(X_train_scaled, y_train)
                val_acc = float(accuracy_score(y_val, model.predict(X_val_scaled)))
                results.append(
                    {
                        "k": int(k),
                        "weights": weights,
                        "metric": metric,
                        "val_acc": val_acc,
                    }
                )
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model = model
                    best_cfg = {"k": int(k), "weights": weights, "metric": metric}

    print("\n=== KNN Classifier Validation Tuning (Selection Criterion: Highest Val Acc) ===")
    print(f"{'k':>4s} | {'weights':>9s} | {'metric':>10s} | {'Val Acc':>8s} | Selected")
    print("-" * 52)
    for r in results:
        is_best = (
            r["k"] == best_cfg["k"]
            and r["weights"] == best_cfg["weights"]
            and r["metric"] == best_cfg["metric"]
        )
        marker = "  <-- best" if is_best else ""
        print(
            f"{r['k']:4d} | {r['weights']:>9s} | {r['metric']:>10s} | "
            f"{r['val_acc']:8.4f} |{marker}"
        )
    print(
        f"Best KNN Config: k={best_cfg['k']}, weights='{best_cfg['weights']}', "
        f"metric='{best_cfg['metric']}' | Best Validation Accuracy: {best_val_acc:.4f}"
    )

    tuning_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    styles = [
        ("euclidean", "uniform", "#2b6cb0", "-o"),
        ("euclidean", "distance", "#3182ce", "--s"),
        ("manhattan", "uniform", "#dd6b20", "-^"),
        ("manhattan", "distance", "#c53030", "--D"),
    ]
    for metric, weights, color, fmt in styles:
        subset = [r for r in results if r["metric"] == metric and r["weights"] == weights]
        ks = [r["k"] for r in subset]
        accs = [r["val_acc"] for r in subset]
        ax.plot(ks, accs, fmt, color=color, linewidth=1.8, label=f"{metric} / {weights}")

    ax.scatter(
        [best_cfg["k"]],
        [best_val_acc],
        s=150,
        facecolors="none",
        edgecolors="#1a202c",
        linewidth=2.3,
        zorder=5,
        label=f"Best (k={best_cfg['k']}, {best_cfg['metric']}, {best_cfg['weights']})",
    )
    ax.set_title("KNN Classifier Hyperparameter Tuning (Validation Accuracy vs. k)")
    ax.set_xlabel("Number of Neighbors (k)")
    ax.set_ylabel("Validation Accuracy")
    ax.set_xticks(k_values)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(tuning_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved KNN tuning curve plot: {tuning_plot_path}")

    return best_model, best_cfg, best_val_acc, results


def evaluate_and_export_knn(
    best_knn: KNeighborsClassifier,
    best_cfg: dict,
    splits: dict[str, np.ndarray],
    cm_path: Path = KNN_CM_PLOT_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict:
    classes = [str(c) for c in splits["classes"]]
    y_test = splits["y_test"]
    y_pred = best_knn.predict(splits["X_test_scaled"])

    test_acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    report_text = classification_report(y_test, y_pred, target_names=classes, digits=4)
    cm = confusion_matrix(y_test, y_pred)
    top_conf = _top_confused_pairs(cm, classes)

    _plot_confusion_matrix(
        cm,
        classes,
        f"KNN Classifier Confusion Matrix\n(k={best_cfg['k']}, {best_cfg['metric']}, {best_cfg['weights']}, Test Acc={test_acc:.4f})",
        cm_path,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    knn_path = models_dir / "image_knn.joblib"
    joblib.dump(best_knn, knn_path)

    print("\n=== KNN Classifier Final Test Evaluation (Single Evaluation) ===")
    print(
        f"Selected Model : KNeighborsClassifier(n_neighbors={best_cfg['k']}, "
        f"weights='{best_cfg['weights']}', metric='{best_cfg['metric']}')"
    )
    print(f"Test Accuracy  : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print("\nClassification Report (KNN Test Set):")
    print(report_text)
    print(f"Saved KNN confusion matrix heatmap: {cm_path}")
    print("Top Confused Class Pairs (KNN True -> Predicted):")
    for count, t_name, p_name, pct in top_conf[:6]:
        print(f"  - {t_name:<10s} -> {p_name:<10s}: {count:2d} ({pct:5.1f}% of true {t_name})")
    print(f"Exported KNN model: {knn_path} ({knn_path.stat().st_size / 1024.0:.2f} KB)")

    return {
        "test_acc": test_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "top_confusions": top_conf,
        "cm_path": cm_path,
        "knn_path": knn_path,
    }


def run_kmeans_clustering(
    splits: dict[str, np.ndarray],
    k_scan: list[int] = KMEANS_K_SCAN,
    random_state: int = RANDOM_STATE,
    cm_path: Path = KMEANS_CM_PLOT_PATH,
) -> dict:
    X_train_scaled = splits["X_train_scaled"]
    X_val_scaled = splits["X_val_scaled"]
    X_test_scaled = splits["X_test_scaled"]
    y_train = splits["y_train"]
    y_test = splits["y_test"]
    classes = [str(c) for c in splits["classes"]]
    n_classes = len(classes)

    print("\n=== K-Means Silhouette Scan (Features Only, Unsupervised) ===")
    print(f"{'K':>3s} | {'Train Silhouette':>16s} | {'Val Silhouette':>14s}")
    print("-" * 40)
    for k in k_scan:
        km_tmp = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        tr_c = km_tmp.fit_predict(X_train_scaled)
        va_c = km_tmp.predict(X_val_scaled)
        tr_sil = float(silhouette_score(X_train_scaled, tr_c))
        va_sil = float(silhouette_score(X_val_scaled, va_c))
        print(f"{k:3d} | {tr_sil:16.4f} | {va_sil:14.4f}")

    kmeans = KMeans(n_clusters=n_classes, n_init=10, random_state=random_state)
    train_clusters = kmeans.fit_predict(X_train_scaled)
    test_clusters = kmeans.predict(X_test_scaled)

    train_sil = float(silhouette_score(X_train_scaled, train_clusters))
    test_sil = float(silhouette_score(X_test_scaled, test_clusters))

    cluster_to_label: dict[int, int] = {}
    print("\n=== K-Means (K=5) Training Cluster-to-Label Mapping (Leak-Free) ===")
    header = "Cluster | " + " | ".join(f"{c:>9s}" for c in classes) + " | Total | Mapped Label | Purity"
    print(header)
    print("-" * len(header))
    for cluster_id in range(n_classes):
        mask = train_clusters == cluster_id
        counts = [int(np.sum(y_train[mask] == c_idx)) for c_idx in range(n_classes)]
        total_in_cluster = int(np.sum(mask))
        majority_idx = int(np.argmax(counts))
        cluster_to_label[cluster_id] = majority_idx
        purity = float(counts[majority_idx]) / float(total_in_cluster) if total_in_cluster > 0 else 0.0
        counts_str = " | ".join(f"{cnt:9d}" for cnt in counts)
        print(
            f"{cluster_id:7d} | {counts_str} | {total_in_cluster:5d} | "
            f"{classes[majority_idx]:<12s} | {purity:6.2%}"
        )

    y_test_mapped = np.asarray([cluster_to_label[int(cid)] for cid in test_clusters], dtype=np.int64)
    test_acc = float(accuracy_score(y_test, y_test_mapped))
    macro_f1 = float(f1_score(y_test, y_test_mapped, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_test_mapped, average="weighted", zero_division=0))
    report_text = classification_report(
        y_test, y_test_mapped, target_names=classes, digits=4, zero_division=0
    )
    cm = confusion_matrix(y_test, y_test_mapped)

    _plot_confusion_matrix(
        cm,
        classes,
        f"K-Means (K=5, Mapped) Confusion Matrix\n(Test Acc={test_acc:.4f}, Test Silhouette={test_sil:.4f})",
        cm_path,
    )

    print("\n=== K-Means Post-Mapping Test Evaluation ===")
    print(f"Train Silhouette Score : {train_sil:.4f}")
    print(f"Test Silhouette Score  : {test_sil:.4f}")
    print(f"Post-Mapping Test Acc  : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print("\nClassification Report (K-Means Mapped Test Set):")
    print(report_text)
    print(f"Saved K-Means confusion matrix heatmap: {cm_path}")
    print(
        "Supervised vs. Unsupervised Note: K-Means optimizes Euclidean cluster variance "
        "without class labels, so visually overlapping flower colors can pull multiple clusters "
        "to the same majority class while leaving other classes unrepresented; Logistic Regression "
        "and KNN directly use training labels to separate class boundaries."
    )

    return {
        "test_acc": test_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "train_silhouette": train_sil,
        "test_silhouette": test_sil,
        "cluster_to_label": {cid: classes[lbl] for cid, lbl in cluster_to_label.items()},
        "cm_path": cm_path,
    }


def compare_all_part_b_models(
    splits: dict[str, np.ndarray],
    knn_res: dict,
    kmeans_res: dict,
    models_dir: Path = MODELS_DIR,
) -> dict:
    logreg_path = models_dir / "image_logreg.joblib"
    if not logreg_path.is_file():
        raise FileNotFoundError(f"Missing Abo Asal's LogReg model: {logreg_path}")
    logreg = joblib.load(logreg_path)

    y_test = splits["y_test"]
    lr_pred = logreg.predict(splits["X_test_scaled"])
    lr_acc = float(accuracy_score(y_test, lr_pred))
    lr_macro_f1 = float(f1_score(y_test, lr_pred, average="macro"))
    lr_weighted_f1 = float(f1_score(y_test, lr_pred, average="weighted"))

    print("\n=== Part B Full Model Comparison (Same Test Set, N=412) ===")
    print(
        f"{'Model':<26s} | {'Type':<12s} | {'Test Acc':>8s} | "
        f"{'Macro F1':>8s} | {'Weighted F1':>11s} | {'Silhouette':>10s}"
    )
    print("-" * 89)
    print(
        f"{'Logistic Regression':<26s} | {'Supervised':<12s} | {lr_acc:8.4f} | "
        f"{lr_macro_f1:8.4f} | {lr_weighted_f1:11.4f} | {'N/A':>10s}"
    )
    print(
        f"{'KNN Classifier':<26s} | {'Supervised':<12s} | {knn_res['test_acc']:8.4f} | "
        f"{knn_res['macro_f1']:8.4f} | {knn_res['weighted_f1']:11.4f} | {'N/A':>10s}"
    )
    print(
        f"{'K-Means (K=5, mapped)':<26s} | {'Unsupervised':<12s} | {kmeans_res['test_acc']:8.4f} | "
        f"{kmeans_res['macro_f1']:8.4f} | {kmeans_res['weighted_f1']:11.4f} | "
        f"{kmeans_res['test_silhouette']:10.4f}"
    )

    return {
        "logreg": {"acc": lr_acc, "macro_f1": lr_macro_f1, "weighted_f1": lr_weighted_f1},
        "knn": knn_res,
        "kmeans": kmeans_res,
    }


def main() -> None:
    splits = load_handoff_splits()
    best_knn, best_cfg, best_val_acc, _ = tune_knn_classifier(
        splits["X_train_scaled"],
        splits["y_train"],
        splits["X_val_scaled"],
        splits["y_val"],
    )
    knn_res = evaluate_and_export_knn(best_knn, best_cfg, splits)
    kmeans_res = run_kmeans_clustering(splits)
    comp = compare_all_part_b_models(splits, knn_res, kmeans_res)

    print("\n=== Part B Report-Ready Summary (Abdelrahman) ===")
    print(
        f"Best KNN     : k={best_cfg['k']}, weights='{best_cfg['weights']}', "
        f"metric='{best_cfg['metric']}' (val_acc={best_val_acc:.4f}, test_acc={knn_res['test_acc']:.4f})"
    )
    print(
        f"K-Means (K=5): mapping={kmeans_res['cluster_to_label']}, "
        f"test_acc={kmeans_res['test_acc']:.4f}, test_silhouette={kmeans_res['test_silhouette']:.4f}"
    )
    print(
        f"Comparison   : LogReg={comp['logreg']['acc']:.4f}, KNN={knn_res['test_acc']:.4f}, "
        f"K-Means={kmeans_res['test_acc']:.4f}"
    )
    print(f"Exported     : {knn_res['knn_path']}")


if __name__ == "__main__":
    main()
