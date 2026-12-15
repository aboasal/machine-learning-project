# Bonus 2 - Ensemble Approach: Soft Voting Classifier on Part B (Images)
# Combines our two tuned Part B classifiers and compares them on the exact same test set.

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"
WEIGHT_OPTIONS = [(1, 1), (2, 1), (3, 1), (1, 2)]

# %% 1. Load shared Part B splits
data = np.load(HERE / "flowers_splits.npz")
X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
classes = [str(c) for c in data["classes"]]

# %% 2. Tune soft voting weights on the validation set using our two tuned base models
best_voting, best_weights, best_val_acc = None, None, -1.0
for w in WEIGHT_OPTIONS:
    vc = VotingClassifier(
        estimators=[
            ("logreg", LogisticRegression(C=0.01, max_iter=2000, random_state=RANDOM_STATE)),
            ("knn", KNeighborsClassifier(n_neighbors=15, weights="distance")),
        ],
        voting="soft",
        weights=w,
    )
    vc.fit(X_train, y_train)
    val_acc = accuracy_score(y_val, vc.predict(X_val))
    print(f"weights={w} -> Val Accuracy: {val_acc:.4f}")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_weights = w
        best_voting = vc

print(f"\nSelected soft voting weights={best_weights} (Val Accuracy={best_val_acc:.4f})")

# %% 3. Single evaluation on the 412 test images
ens_pred = best_voting.predict(X_test)
ens_acc = accuracy_score(y_test, ens_pred)
print(f"\nEnsemble Test Accuracy: {ens_acc:.4f}")
print(classification_report(y_test, ens_pred, target_names=classes, digits=4))

cm = confusion_matrix(y_test, ens_pred)
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
ax.set_title(f"Soft Voting Ensemble Confusion Matrix (weights={best_weights}, Acc={ens_acc:.4f})")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
fig.tight_layout()
fig.savefig(HERE / "bonus_voting_confusion_matrix.png", dpi=120)
plt.close()

# %% 4. Compare the ensemble against the saved base models on the same test set
logreg = joblib.load(MODELS / "image_logreg.joblib")
knn = joblib.load(MODELS / "image_knn.joblib")

rows = []
for name, model in [
    ("Logistic Regression (C=0.01)", logreg),
    ("KNN Classifier (k=15, distance)", knn),
    (f"Soft Voting Ensemble {best_weights}", best_voting),
]:
    pred = model.predict(X_test)
    rows.append(
        {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Macro Precision": precision_score(y_test, pred, average="macro"),
            "Macro Recall": recall_score(y_test, pred, average="macro"),
            "Macro F1": f1_score(y_test, pred, average="macro"),
        }
    )

print("Part B Test Comparison (n=412):\n", pd.DataFrame(rows).to_string(index=False))
