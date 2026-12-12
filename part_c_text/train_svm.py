from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC

if __package__:
    from .text_utils import clean_text
else:
    _PART_C_DIR = Path(__file__).resolve().parent
    if str(_PART_C_DIR) not in sys.path:
        sys.path.insert(0, str(_PART_C_DIR))
    from text_utils import clean_text

RANDOM_STATE = 42
C_VALUES = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
CLASS_WEIGHTS = [None, "balanced"]

PART_C_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PART_C_DIR.parent
SPLITS_PATH = PART_C_DIR / "sms_splits.joblib"
TUNING_PLOT_PATH = PART_C_DIR / "svm_tuning_curve.png"
CM_PLOT_PATH = PART_C_DIR / "svm_confusion_matrix.png"
MODELS_DIR = PROJECT_ROOT / "models"


def load_handoff_splits(splits_path: Path = SPLITS_PATH) -> dict:
    if not splits_path.is_file():
        raise FileNotFoundError(f"Missing handoff splits file: {splits_path}")

    splits = joblib.load(splits_path)
    print("=== Part C (Yasser): Loaded SMS Spam Handoff Splits ===")
    print(f"Splits path     : {splits_path}")
    print(f"Classes         : {splits['classes']}")
    print(f"Vocabulary Size : {splits['vocab_size']}")
    print(
        f"Train matrix    : {splits['X_train_vec'].shape} | "
        f"ham={int(np.sum(splits['y_train'] == 0))}, spam={int(np.sum(splits['y_train'] == 1))}"
    )
    print(
        f"Val matrix      : {splits['X_val_vec'].shape} | "
        f"ham={int(np.sum(splits['y_val'] == 0))}, spam={int(np.sum(splits['y_val'] == 1))}"
    )
    print(
        f"Test matrix     : {splits['X_test_vec'].shape} | "
        f"ham={int(np.sum(splits['y_test'] == 0))}, spam={int(np.sum(splits['y_test'] == 1))}"
    )
    return splits


def tune_linear_svm(
    X_train_vec,
    y_train: np.ndarray,
    X_val_vec,
    y_val: np.ndarray,
    c_values: list[float] = C_VALUES,
    class_weights: list = CLASS_WEIGHTS,
    random_state: int = RANDOM_STATE,
    tuning_plot_path: Path = TUNING_PLOT_PATH,
) -> tuple[LinearSVC, dict, dict[str, float], list[dict]]:
    results: list[dict] = []
    best_model = None
    best_cfg: dict = {}
    best_score = (-1.0, -1.0)
    best_val_metrics: dict[str, float] = {}

    for cw in class_weights:
        cw_label = "none" if cw is None else str(cw)
        for c in c_values:
            model = LinearSVC(
                C=c,
                class_weight=cw,
                random_state=random_state,
                max_iter=5000,
            )
            model.fit(X_train_vec, y_train)
            val_pred = model.predict(X_val_vec)
            val_acc = float(accuracy_score(y_val, val_pred))
            spam_prec = float(precision_score(y_val, val_pred, pos_label=1, zero_division=0))
            spam_rec = float(recall_score(y_val, val_pred, pos_label=1, zero_division=0))
            spam_f1 = float(f1_score(y_val, val_pred, pos_label=1, zero_division=0))
            row = {
                "C": float(c),
                "class_weight": cw_label,
                "val_acc": val_acc,
                "spam_prec": spam_prec,
                "spam_rec": spam_rec,
                "spam_f1": spam_f1,
            }
            results.append(row)
            score = (spam_f1, val_acc)
            if score > best_score:
                best_score = score
                best_model = model
                best_cfg = {"C": float(c), "class_weight": cw}
                best_val_metrics = {
                    "val_acc": val_acc,
                    "spam_prec": spam_prec,
                    "spam_rec": spam_rec,
                    "spam_f1": spam_f1,
                }

    print("\n=== Linear SVM Validation Tuning (Selection Criterion: Highest Val Spam F1, then Val Acc) ===")
    print(
        f"{'C':>6s} | {'class_weight':>12s} | {'Val Acc':>8s} | "
        f"{'Spam Prec':>9s} | {'Spam Rec':>8s} | {'Spam F1':>8s} | Selected"
    )
    print("-" * 78)
    best_cw_label = "none" if best_cfg["class_weight"] is None else str(best_cfg["class_weight"])
    for r in results:
        is_best = r["C"] == best_cfg["C"] and r["class_weight"] == best_cw_label
        marker = "  <-- best" if is_best else ""
        print(
            f"{r['C']:6.2f} | {r['class_weight']:>12s} | {r['val_acc']:8.4f} | "
            f"{r['spam_prec']:9.4f} | {r['spam_rec']:8.4f} | {r['spam_f1']:8.4f} |{marker}"
        )
    print(
        f"Best Config: C={best_cfg['C']}, class_weight={best_cfg['class_weight']} | "
        f"Val Acc={best_val_metrics['val_acc']:.4f}, Val Spam F1={best_val_metrics['spam_f1']:.4f}"
    )

    tuning_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for cw_label, color, style in [("none", "#2b6cb0", "-o"), ("balanced", "#dd6b20", "--s")]:
        subset = [r for r in results if r["class_weight"] == cw_label]
        xs = [r["C"] for r in subset]
        accs = [r["val_acc"] for r in subset]
        f1s = [r["spam_f1"] for r in subset]
        axes[0].plot(xs, accs, style, color=color, linewidth=2, label=f"class_weight={cw_label}")
        axes[1].plot(xs, f1s, style, color=color, linewidth=2, label=f"class_weight={cw_label}")

    axes[0].scatter(
        [best_cfg["C"]],
        [best_val_metrics["val_acc"]],
        s=130,
        facecolors="none",
        edgecolors="#e53e3e",
        linewidth=2.2,
        zorder=5,
        label=f"Selected (C={best_cfg['C']})",
    )
    axes[1].scatter(
        [best_cfg["C"]],
        [best_val_metrics["spam_f1"]],
        s=130,
        facecolors="none",
        edgecolors="#e53e3e",
        linewidth=2.2,
        zorder=5,
        label=f"Selected (C={best_cfg['C']})",
    )
    for ax, ylabel, title in [
        (axes[0], "Validation Accuracy", "Validation Accuracy vs. C"),
        (axes[1], "Validation Spam F1", "Validation Spam F1 vs. C"),
    ]:
        ax.set_xscale("log")
        ax.set_xlabel("Regularization C (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right")

    fig.suptitle("Linear SVM Hyperparameter Tuning (Validation Set)", fontsize=12)
    fig.tight_layout()
    fig.savefig(tuning_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved tuning curve plot: {tuning_plot_path}")

    return best_model, best_cfg, best_val_metrics, results


def evaluate_and_compare_test(
    best_svm: LinearSVC,
    best_cfg: dict,
    splits: dict,
    cm_plot_path: Path = CM_PLOT_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict:
    X_test_vec = splits["X_test_vec"]
    y_test = splits["y_test"]
    X_test_text_raw = splits["X_test_text_raw"]
    classes = splits["classes"]

    svm_pred = best_svm.predict(X_test_vec)
    svm_acc = float(accuracy_score(y_test, svm_pred))
    svm_spam_prec = float(precision_score(y_test, svm_pred, pos_label=1))
    svm_spam_rec = float(recall_score(y_test, svm_pred, pos_label=1))
    svm_spam_f1 = float(f1_score(y_test, svm_pred, pos_label=1))
    svm_macro_f1 = float(f1_score(y_test, svm_pred, average="macro"))
    svm_report = classification_report(y_test, svm_pred, target_names=classes, digits=4)
    cm = confusion_matrix(y_test, svm_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    cm_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_title(
        f"Text Linear SVM Confusion Matrix\n(C={best_cfg['C']}, class_weight={best_cfg['class_weight']}, Test Acc={svm_acc:.4f})",
        fontsize=11,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(cm_plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    false_positives = []
    false_negatives = []
    for idx, (yt, yp) in enumerate(zip(y_test, svm_pred)):
        snippet = str(X_test_text_raw[idx]).replace("\n", " ")[:120]
        if yt == 0 and yp == 1:
            false_positives.append(snippet)
        elif yt == 1 and yp == 0:
            false_negatives.append(snippet)

    print("\n=== Final Test Set Evaluation (Single Evaluation) ===")
    print(
        f"Selected Model : LinearSVC(C={best_cfg['C']}, "
        f"class_weight={best_cfg['class_weight']}, max_iter=5000, random_state={RANDOM_STATE})"
    )
    print(f"Test Accuracy  : {svm_acc:.4f} ({svm_acc * 100:.2f}%)")
    print(f"Confusion Mat  : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("\nClassification Report (Test Set):")
    print(svm_report)
    print(f"Saved confusion matrix heatmap: {cm_plot_path}")

    print(f"\n=== Error Analysis (FP={len(false_positives)}, FN={len(false_negatives)}) ===")
    print(f"False Positives (ham predicted as spam, showing up to 5 of {len(false_positives)}):")
    if false_positives:
        for msg in false_positives[:5]:
            print(f"  - {msg}")
    else:
        print("  - None (0 false positives)")
    print(f"False Negatives (spam predicted as ham, showing up to 5 of {len(false_negatives)}):")
    if false_negatives:
        for msg in false_negatives[:5]:
            print(f"  - {msg}")
    else:
        print("  - None (0 false negatives)")

    logreg_path = models_dir / "text_logreg.joblib"
    if not logreg_path.is_file():
        raise FileNotFoundError(f"Missing Omar Mohamed's LogReg model: {logreg_path}")
    logreg_model = joblib.load(logreg_path)
    lr_pred = logreg_model.predict(X_test_vec)
    lr_acc = float(accuracy_score(y_test, lr_pred))
    lr_spam_prec = float(precision_score(y_test, lr_pred, pos_label=1))
    lr_spam_rec = float(recall_score(y_test, lr_pred, pos_label=1))
    lr_spam_f1 = float(f1_score(y_test, lr_pred, pos_label=1))
    lr_macro_f1 = float(f1_score(y_test, lr_pred, average="macro"))

    print("\n=== Part C Model Comparison (Same Test Set, N=776) ===")
    print(
        f"{'Model':<22s} | {'Accuracy':>8s} | {'Spam Prec':>9s} | "
        f"{'Spam Rec':>8s} | {'Spam F1':>8s} | {'Macro F1':>8s}"
    )
    print("-" * 77)
    print(
        f"{'Logistic Regression':<22s} | {lr_acc:8.4f} | {lr_spam_prec:9.4f} | "
        f"{lr_spam_rec:8.4f} | {lr_spam_f1:8.4f} | {lr_macro_f1:8.4f}"
    )
    print(
        f"{'Linear SVM (LinearSVC)':<22s} | {svm_acc:8.4f} | {svm_spam_prec:9.4f} | "
        f"{svm_spam_rec:8.4f} | {svm_spam_f1:8.4f} | {svm_macro_f1:8.4f}"
    )

    return {
        "svm_acc": svm_acc,
        "svm_spam_prec": svm_spam_prec,
        "svm_spam_rec": svm_spam_rec,
        "svm_spam_f1": svm_spam_f1,
        "svm_macro_f1": svm_macro_f1,
        "lr_acc": lr_acc,
        "lr_spam_f1": lr_spam_f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "cm_plot_path": cm_plot_path,
    }


def export_and_smoke_test(
    best_svm: LinearSVC,
    classes: list[str],
    models_dir: Path = MODELS_DIR,
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    svm_path = models_dir / "text_svm.joblib"
    joblib.dump(best_svm, svm_path)
    print(f"\nExported Linear SVM model: {svm_path} ({svm_path.stat().st_size / 1024.0:.2f} KB)")

    logreg_path = models_dir / "text_logreg.joblib"
    vec_path = models_dir / "text_vectorizer.joblib"
    for p in [logreg_path, svm_path, vec_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing Part C GUI artifact: {p}")

    logreg = joblib.load(logreg_path)
    svm = joblib.load(svm_path)
    vectorizer = joblib.load(vec_path)

    samples = [
        ("ham", "Hey, are we still meeting at the library around 4pm today?"),
        ("spam", "URGENT! You have WON a FREE £1000 prize! Call 09061701461 now to claim!"),
    ]
    print("\n=== Part C GUI Artifact Smoke Test ===")
    for expected_label, raw_msg in samples:
        vec = vectorizer.transform([clean_text(raw_msg)])
        lr_label = classes[int(logreg.predict(vec)[0])]
        svm_label = classes[int(svm.predict(vec)[0])]
        print(
            f"  [expected={expected_label:<4s}] LogReg={lr_label:<4s}, "
            f"LinearSVM={svm_label:<4s} | {raw_msg[:55]}"
        )
    return svm_path


def main() -> None:
    splits = load_handoff_splits()
    best_svm, best_cfg, best_val_metrics, _ = tune_linear_svm(
        splits["X_train_vec"],
        splits["y_train"],
        splits["X_val_vec"],
        splits["y_val"],
    )
    eval_res = evaluate_and_compare_test(best_svm, best_cfg, splits)
    svm_path = export_and_smoke_test(best_svm, splits["classes"])

    print("\n=== Part C Report-Ready Summary (Yasser) ===")
    print(
        f"Splits       : train={len(splits['y_train'])}, val={len(splits['y_val'])}, "
        f"test={len(splits['y_test'])}, vocab_size={splits['vocab_size']}"
    )
    print(
        f"Best SVM     : C={best_cfg['C']}, class_weight={best_cfg['class_weight']} "
        f"(val_acc={best_val_metrics['val_acc']:.4f}, val_spam_f1={best_val_metrics['spam_f1']:.4f})"
    )
    print(
        f"Test SVM     : accuracy={eval_res['svm_acc']:.4f}, spam_prec={eval_res['svm_spam_prec']:.4f}, "
        f"spam_rec={eval_res['svm_spam_rec']:.4f}, spam_f1={eval_res['svm_spam_f1']:.4f}, "
        f"FP={eval_res['fp']}, FN={eval_res['fn']}"
    )
    print(
        f"vs LogReg    : LogReg acc={eval_res['lr_acc']:.4f} / spam_f1={eval_res['lr_spam_f1']:.4f} "
        f"vs SVM acc={eval_res['svm_acc']:.4f} / spam_f1={eval_res['svm_spam_f1']:.4f}"
    )
    print(f"Exported     : {svm_path}")


if __name__ == "__main__":
    main()
