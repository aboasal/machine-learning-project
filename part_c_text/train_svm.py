# Part C - Text Classification: Linear SVM Tuning, Evaluation & Comparison
# Owner: Yasser

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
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

from text_utils import CLASSES

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
C_VALUES = [0.01, 0.1, 0.5, 1, 5, 10]

# %% 1. Load handoff splits created by train_logreg.py
splits = joblib.load(HERE / "sms_splits.joblib")
X_train, X_val, X_test = splits["X_train"], splits["X_val"], splits["X_test"]
y_train, y_val, y_test = splits["y_train"], splits["y_val"], splits["y_test"]
test_texts = splits["test_texts"]
print(f"Loaded splits -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

# %% 2. Tune LinearSVC regularization C on validation set by spam F1
# Select by spam F1 because ~87% of messages are ham, making raw accuracy less informative.
val_f1s = []
best_svm, best_c, best_f1 = None, None, -1.0

for c in C_VALUES:
    model = LinearSVC(C=c, random_state=RANDOM_STATE, max_iter=5000)
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    spam_f1 = f1_score(y_val, val_pred, pos_label=1)
    val_f1s.append(spam_f1)
    print(f"C={c:<4} -> Val Acc: {accuracy_score(y_val, val_pred):.4f}, Val Spam F1: {spam_f1:.4f}")
    if spam_f1 > best_f1:
        best_f1, best_c, best_svm = spam_f1, c, model

print(f"\nBest C={best_c} (Val Spam F1={best_f1:.4f})")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(C_VALUES, val_f1s, marker="o")
ax.set_xscale("log")
ax.set_title("Linear SVM Tuning (Validation Spam F1)")
ax.set_xlabel("C (log scale)")
ax.set_ylabel("Validation Spam F1")
fig.tight_layout()
fig.savefig(HERE / "svm_tuning_curve.png", dpi=120)
plt.close()

# %% 3. Single evaluation on test set + error analysis
svm_pred = best_svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
print(f"\nSVM Test Accuracy: {svm_acc:.4f}")
print(classification_report(y_test, svm_pred, target_names=CLASSES, digits=4))

cm = confusion_matrix(y_test, svm_pred)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
ax.set_title(f"Linear SVM Confusion Matrix (C={best_c}, Acc={svm_acc:.4f})")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
fig.tight_layout()
fig.savefig(HERE / "svm_confusion_matrix.png", dpi=120)
plt.close()

fps = [str(txt)[:90] for yt, yp, txt in zip(y_test, svm_pred, test_texts) if yt == 0 and yp == 1]
fns = [str(txt)[:90] for yt, yp, txt in zip(y_test, svm_pred, test_texts) if yt == 1 and yp == 0]
print(f"False Positives ({len(fps)}):", fps[:3])
print(f"False Negatives ({len(fns)}):", fns[:3])

# %% 4. Compare Linear SVM vs Logistic Regression on the same test set
logreg = joblib.load(MODELS / "text_logreg.joblib")
lr_pred = logreg.predict(X_test)

comp = pd.DataFrame(
    [
        {
            "Model": "Logistic Regression",
            "Accuracy": accuracy_score(y_test, lr_pred),
            "Spam Precision": precision_score(y_test, lr_pred, pos_label=1),
            "Spam Recall": recall_score(y_test, lr_pred, pos_label=1),
            "Spam F1": f1_score(y_test, lr_pred, pos_label=1),
        },
        {
            "Model": f"Linear SVM (C={best_c})",
            "Accuracy": svm_acc,
            "Spam Precision": precision_score(y_test, svm_pred, pos_label=1),
            "Spam Recall": recall_score(y_test, svm_pred, pos_label=1),
            "Spam F1": f1_score(y_test, svm_pred, pos_label=1),
        },
    ]
)
print("\nPart C Model Comparison (Test Set):\n", comp.to_string(index=False))

# %% 5. Save Linear SVM model
joblib.dump(best_svm, MODELS / "text_svm.joblib")
print("Saved:", MODELS / "text_svm.joblib")
