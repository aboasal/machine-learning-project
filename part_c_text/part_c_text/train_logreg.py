from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split

if __package__:
    from .text_utils import CLASSES, LABEL_TO_INT, clean_text
else:
    _PART_C_DIR = Path(__file__).resolve().parent
    if str(_PART_C_DIR) not in sys.path:
        sys.path.insert(0, str(_PART_C_DIR))
    from text_utils import CLASSES, LABEL_TO_INT, clean_text

RANDOM_STATE = 42
MAX_FEATURES = 5000
C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]

PART_C_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PART_C_DIR.parent
DATA_PATH = PART_C_DIR / "spam.csv"
SPLITS_PATH = PART_C_DIR / "sms_splits.joblib"
DIST_PLOT_PATH = PART_C_DIR / "class_distribution.png"
CM_PLOT_PATH = PART_C_DIR / "logreg_confusion_matrix.png"
MODELS_DIR = PROJECT_ROOT / "models"


def load_and_inspect_dataset(
    data_path: Path = DATA_PATH,
    dist_plot_path: Path = DIST_PLOT_PATH,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Raw SMS Spam dataset not found: {data_path}")

    raw_df = pd.read_csv(data_path, encoding="latin-1")
    if {"v1", "v2"}.issubset(raw_df.columns):
        df = raw_df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"}).copy()
    elif {"label", "message"}.issubset(raw_df.columns):
        df = raw_df[["label", "message"]].copy()
    else:
        df = raw_df.iloc[:, :2].copy()
        df.columns = ["label", "message"]

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    raw_total = int(len(df))
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    dup_count = int(df.duplicated(subset=["label", "message"]).sum())

    ham_count_raw = int((df["label"] == "ham").sum())
    spam_count_raw = int((df["label"] == "spam").sum())
    char_lens = df["message"].astype(str).str.len()
    word_lens = df["message"].astype(str).str.split().str.len()
    ham_char_avg = float(char_lens[df["label"] == "ham"].mean())
    spam_char_avg = float(char_lens[df["label"] == "spam"].mean())

    print("=== Part C: SMS Spam Collection Inspection ===")
    print(f"Dataset path   : {data_path}")
    print(f"Raw rows       : {raw_total}")
    print(
        f"Class balance  : ham={ham_count_raw} ({ham_count_raw / raw_total * 100:.2f}%), "
        f"spam={spam_count_raw} ({spam_count_raw / raw_total * 100:.2f}%)"
    )
    print(f"Missing values : {missing_counts}")
    print(f"Duplicate rows : {dup_count}")
    print(
        f"Avg length     : overall={char_lens.mean():.1f} chars / {word_lens.mean():.1f} words "
        f"(ham={ham_char_avg:.1f} chars, spam={spam_char_avg:.1f} chars)"
    )

    dist_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    counts = [ham_count_raw, spam_count_raw]
    colors = ["#2b6cb0", "#dd6b20"]
    bars = ax.bar(CLASSES, counts, color=colors, edgecolor="black", width=0.52)
    for bar, count in zip(bars, counts):
        pct = count / raw_total * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 80,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("SMS Spam Collection — Class Distribution (Raw)")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Messages")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(dist_plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved class distribution plot: {dist_plot_path}")

    df = df.dropna(subset=["label", "message"]).drop_duplicates(
        subset=["label", "message"]
    ).reset_index(drop=True)
    clean_total = int(len(df))
    ham_count_clean = int((df["label"] == "ham").sum())
    spam_count_clean = int((df["label"] == "spam").sum())
    print(
        f"Deduplication  : {raw_total} -> {clean_total} rows "
        f"(ham={ham_count_clean} [{ham_count_clean / clean_total * 100:.2f}%], "
        f"spam={spam_count_clean} [{spam_count_clean / clean_total * 100:.2f}%])"
    )

    y = df["label"].map(LABEL_TO_INT).to_numpy(dtype=np.int64)
    if np.any(pd.isna(y)):
        raise ValueError("Unexpected label values found outside {'ham', 'spam'}.")

    stats = {
        "raw_total": raw_total,
        "ham_raw": ham_count_raw,
        "spam_raw": spam_count_raw,
        "dup_count": dup_count,
        "clean_total": clean_total,
        "ham_clean": ham_count_clean,
        "spam_clean": spam_count_clean,
        "avg_chars": float(char_lens.mean()),
        "avg_words": float(word_lens.mean()),
        "dist_plot_path": dist_plot_path,
    }
    return df, y, stats


def clean_split_and_vectorize(
    df: pd.DataFrame,
    y: np.ndarray,
    max_features: int = MAX_FEATURES,
    random_state: int = RANDOM_STATE,
) -> tuple[dict, TfidfVectorizer]:
    raw_messages = df["message"].astype(str).to_numpy()
    cleaned_messages = np.asarray([clean_text(m) for m in raw_messages], dtype=object)

    print("\n=== Text Cleaning Samples ===")
    for idx in [0, 2, 5]:
        raw_preview = raw_messages[idx][:75].replace("\n", " ")
        clean_preview = cleaned_messages[idx][:75]
        print(f"  [{df['label'].iloc[idx]:<4s}] RAW  : {raw_preview}")
        print(f"         CLEAN: {clean_preview}")

    (
        X_train_clean,
        X_temp_clean,
        X_train_raw,
        X_temp_raw,
        y_train,
        y_temp,
    ) = train_test_split(
        cleaned_messages,
        raw_messages,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    (
        X_val_clean,
        X_test_clean,
        X_val_raw,
        X_test_text_raw,
        y_val,
        y_test,
    ) = train_test_split(
        X_temp_clean,
        X_temp_raw,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train_vec = vectorizer.fit_transform(X_train_clean)
    X_val_vec = vectorizer.transform(X_val_clean)
    X_test_vec = vectorizer.transform(X_test_clean)
    vocab_size = int(len(vectorizer.vocabulary_))

    total = len(y)
    print("\n=== Stratified Split (70% / 15% / 15%) & Train-Only TF-IDF ===")
    print(
        f"Train : {len(y_train):4d} ({len(y_train) / total * 100:.2f}%) | "
        f"ham={int(np.sum(y_train == 0))}, spam={int(np.sum(y_train == 1))}"
    )
    print(
        f"Val   : {len(y_val):4d} ({len(y_val) / total * 100:.2f}%) | "
        f"ham={int(np.sum(y_val == 0))}, spam={int(np.sum(y_val == 1))}"
    )
    print(
        f"Test  : {len(y_test):4d} ({len(y_test) / total * 100:.2f}%) | "
        f"ham={int(np.sum(y_test == 0))}, spam={int(np.sum(y_test == 1))}"
    )
    print(f"Vocabulary Size : {vocab_size} (max_features={max_features})")
    print(
        f"TF-IDF shapes   : train={X_train_vec.shape}, "
        f"val={X_val_vec.shape}, test={X_test_vec.shape}"
    )

    splits_bundle = {
        "X_train_vec": X_train_vec,
        "X_val_vec": X_val_vec,
        "X_test_vec": X_test_vec,
        "X_test_text_raw": X_test_text_raw.tolist(),
        "y_train": y_train.astype(np.int64),
        "y_val": y_val.astype(np.int64),
        "y_test": y_test.astype(np.int64),
        "classes": list(CLASSES),
        "vocab_size": vocab_size,
    }
    return splits_bundle, vectorizer


def save_splits(
    splits_bundle: dict,
    output_path: Path = SPLITS_PATH,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(splits_bundle, output_path)
    size_kb = output_path.stat().st_size / 1024.0
    print(f"\nSaved teammate splits archive: {output_path} ({size_kb:.2f} KB)")
    return output_path


def tune_logistic_regression(
    X_train_vec,
    y_train: np.ndarray,
    X_val_vec,
    y_val: np.ndarray,
    c_values: list[float] = C_VALUES,
    random_state: int = RANDOM_STATE,
) -> tuple[LogisticRegression, float, dict[str, float], list[dict]]:
    results: list[dict] = []
    best_model = None
    best_c = None
    best_score = (-1.0, -1.0)
    best_val_metrics: dict[str, float] = {}

    for c in c_values:
        model = LogisticRegression(C=c, max_iter=1000, random_state=random_state)
        model.fit(X_train_vec, y_train)
        train_acc = float(accuracy_score(y_train, model.predict(X_train_vec)))
        val_pred = model.predict(X_val_vec)
        val_acc = float(accuracy_score(y_val, val_pred))
        val_spam_f1 = float(f1_score(y_val, val_pred, pos_label=1))
        results.append(
            {
                "C": c,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_spam_f1": val_spam_f1,
            }
        )
        score = (val_spam_f1, val_acc)
        if score > best_score:
            best_score = score
            best_c = c
            best_model = model
            best_val_metrics = {"val_acc": val_acc, "val_spam_f1": val_spam_f1}

    print("\n=== Text Logistic Regression Validation Tuning ===")
    print(
        f"{'C':>8s} | {'Train Acc':>10s} | {'Val Acc':>10s} | "
        f"{'Val Spam F1':>11s} | Selected"
    )
    print("-" * 60)
    for row in results:
        marker = "  <-- best" if row["C"] == best_c else ""
        print(
            f"{row['C']:8.2f} | {row['train_acc']:10.4f} | "
            f"{row['val_acc']:10.4f} | {row['val_spam_f1']:11.4f} |{marker}"
        )
    print(
        f"Best C: {best_c} | Val Accuracy: {best_val_metrics['val_acc']:.4f} | "
        f"Val Spam F1: {best_val_metrics['val_spam_f1']:.4f}"
    )
    return best_model, best_c, best_val_metrics, results


def evaluate_on_test(
    best_model: LogisticRegression,
    best_c: float,
    X_test_vec,
    y_test: np.ndarray,
    X_test_text_raw: list[str],
    classes: list[str],
    cm_path: Path = CM_PLOT_PATH,
) -> dict:
    y_pred = best_model.predict(X_test_vec)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_spam_f1 = float(f1_score(y_test, y_pred, pos_label=1))
    report_text = classification_report(
        y_test, y_pred, target_names=classes, digits=4
    )
    cm = confusion_matrix(y_test, y_pred)

    cm_path.parent.mkdir(parents=True, exist_ok=True)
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
        f"Text Logistic Regression Confusion Matrix\n(C={best_c}, Test Acc={test_acc:.4f})",
        fontsize=11,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    misclassified = []
    for idx, (yt, yp) in enumerate(zip(y_test, y_pred)):
        if yt != yp:
            snippet = str(X_test_text_raw[idx]).replace("\n", " ")[:110]
            misclassified.append((classes[int(yt)], classes[int(yp)], snippet))

    print("\n=== Final Test Set Evaluation (Single Evaluation) ===")
    print(f"Model         : LogisticRegression(C={best_c}, max_iter=1000, random_state={RANDOM_STATE})")
    print(f"Test Accuracy : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Test Spam F1  : {test_spam_f1:.4f}")
    print(f"Confusion Mat : TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("\nClassification Report (Test Set):")
    print(report_text)
    print(f"Saved confusion matrix heatmap: {cm_path}")
    print(f"Sample misclassified messages ({len(misclassified)} total errors):")
    for true_lbl, pred_lbl, snippet in misclassified[:5]:
        print(f"  - True={true_lbl:<4s} Pred={pred_lbl:<4s} | {snippet}")

    return {
        "test_acc": test_acc,
        "test_spam_f1": test_spam_f1,
        "cm": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "misclassified_count": len(misclassified),
        "cm_path": cm_path,
    }


def export_models(
    best_model: LogisticRegression,
    vectorizer: TfidfVectorizer,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "text_logreg.joblib"
    vec_path = models_dir / "text_vectorizer.joblib"

    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vec_path)

    exported = {"model": model_path, "vectorizer": vec_path}
    print("\n=== Exported Model Artifacts (joblib) ===")
    for label, path in exported.items():
        size_kb = path.stat().st_size / 1024.0
        print(f"  - {label:<10s}: {path} ({size_kb:.2f} KB)")
    return exported


def print_report_summary(
    stats: dict,
    splits_bundle: dict,
    best_c: float,
    best_val_metrics: dict[str, float],
    eval_results: dict,
    exported_paths: dict[str, Path],
) -> None:
    print("\n=== Part C Report-Ready Summary (Omar Mohamed) ===")
    print(
        f"Dataset      : SMS Spam Collection ({stats['raw_total']} raw rows, "
        f"{stats['dup_count']} duplicates removed -> {stats['clean_total']} unique)"
    )
    print(
        f"Class ratio  : ham={stats['ham_clean']} ({stats['ham_clean'] / stats['clean_total'] * 100:.2f}%), "
        f"spam={stats['spam_clean']} ({stats['spam_clean'] / stats['clean_total'] * 100:.2f}%)"
    )
    print(
        f"Splits       : train={len(splits_bundle['y_train'])}, "
        f"val={len(splits_bundle['y_val'])}, test={len(splits_bundle['y_test'])} "
        f"(stratified, random_state={RANDOM_STATE})"
    )
    print(
        f"Features     : TF-IDF (fit on train only, max_features={MAX_FEATURES}) -> "
        f"vocab_size={splits_bundle['vocab_size']}"
    )
    print(
        f"Val tuning   : best C={best_c} (val_acc={best_val_metrics['val_acc']:.4f}, "
        f"val_spam_f1={best_val_metrics['val_spam_f1']:.4f})"
    )
    print(
        f"Test result  : accuracy={eval_results['test_acc']:.4f}, "
        f"spam_f1={eval_results['test_spam_f1']:.4f}, "
        f"FP={eval_results['fp']}, FN={eval_results['fn']}"
    )
    print(
        f"Plots        : {stats['dist_plot_path']}, {eval_results['cm_path']}"
    )
    print(
        "Exports      : " + ", ".join(str(p) for p in exported_paths.values())
    )


def main() -> None:
    df, y, stats = load_and_inspect_dataset()
    splits_bundle, vectorizer = clean_split_and_vectorize(df, y)
    save_splits(splits_bundle)
    best_model, best_c, best_val_metrics, _ = tune_logistic_regression(
        splits_bundle["X_train_vec"],
        splits_bundle["y_train"],
        splits_bundle["X_val_vec"],
        splits_bundle["y_val"],
    )
    eval_results = evaluate_on_test(
        best_model,
        best_c,
        splits_bundle["X_test_vec"],
        splits_bundle["y_test"],
        splits_bundle["X_test_text_raw"],
        splits_bundle["classes"],
    )
    exported_paths = export_models(best_model, vectorizer)
    print_report_summary(
        stats,
        splits_bundle,
        best_c,
        best_val_metrics,
        eval_results,
        exported_paths,
    )


if __name__ == "__main__":
    main()
