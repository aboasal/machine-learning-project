# Part B - Image Classification & Clustering: KNN Classifier and K-Means
# Owner: Abdelrahman

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, silhouette_score
from sklearn.neighbors import KNeighborsClassifier

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31]
WEIGHTS = ["uniform", "distance"]


def save_cm(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close()


# %% 1. Load handoff splits created by train_logreg.py
data = np.load(HERE / "flowers_splits.npz")
X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
classes = [str(c) for c in data["classes"]]
print(f"Loaded splits -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

# %% 2. Tune KNN Classifier on validation set
knn_rows = []
best_knn, best_cfg, best_val_acc = None, None, -1.0

for w in WEIGHTS:
    for k in K_VALUES:
        model = KNeighborsClassifier(n_neighbors=k, weights=w)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_val, model.predict(X_val))
        knn_rows.append({"k": k, "weights": w, "val_acc": acc})
        print(f"k={k:2d}, weights={w:<8s} -> Val Acc: {acc:.4f}")
        if acc > best_val_acc:
            best_val_acc, best_cfg, best_knn = acc, (k, w), model

print(f"\nBest KNN: k={best_cfg[0]}, weights={best_cfg[1]} (Val Acc={best_val_acc:.4f})")

res_df = pd.DataFrame(knn_rows)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for w in WEIGHTS:
    sub = res_df[res_df["weights"] == w]
    ax.plot(sub["k"], sub["val_acc"], marker="o", label=f"weights={w}")
ax.set_title("Image KNN Validation Accuracy vs k")
ax.set_xlabel("k (n_neighbors)")
ax.set_ylabel("Validation Accuracy")
ax.set_xticks(K_VALUES)
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "knn_tuning_curve.png", dpi=120)
plt.close()

# %% 3. Evaluate best KNN on test set and save model
knn_pred = best_knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)
print(f"\nKNN Test Accuracy: {knn_acc:.4f}")
print(classification_report(y_test, knn_pred, target_names=classes, digits=4))
save_cm(
    confusion_matrix(y_test, knn_pred),
    classes,
    f"KNN Confusion Matrix (k={best_cfg[0]}, {best_cfg[1]}, Acc={knn_acc:.4f})",
    HERE / "knn_confusion_matrix.png",
)
joblib.dump(best_knn, MODELS / "image_knn.joblib")

# %% 4. K-Means clustering (unsupervised)
# Fit K-Means on X_train features only without passing any labels.
kmeans = KMeans(n_clusters=len(classes), n_init=10, random_state=RANDOM_STATE)
train_clusters = kmeans.fit_predict(X_train)

true_names = [classes[i] for i in y_train]
ct = pd.crosstab(pd.Series(train_clusters, name="Cluster"), pd.Series(true_names, name="True Label"))
print("\nK-Means Train Cluster vs True Label:\n", ct)

# Map each cluster to its most frequent training label (fit on train only to avoid test leakage)
cluster_map = {}
for cid in range(len(classes)):
    mask = train_clusters == cid
    majority_idx = int(np.bincount(y_train[mask], minlength=len(classes)).argmax())
    cluster_map[cid] = majority_idx
print("Cluster-to-label mapping:", {cid: classes[lbl] for cid, lbl in cluster_map.items()})

test_clusters = kmeans.predict(X_test)
km_pred = np.array([cluster_map[c] for c in test_clusters])
km_acc = accuracy_score(y_test, km_pred)
train_sil = silhouette_score(X_train, train_clusters)
test_sil = silhouette_score(X_test, test_clusters)

print(f"\nK-Means Post-Mapping Test Accuracy: {km_acc:.4f}")
print(f"Silhouette Score -> train: {train_sil:.4f}, test: {test_sil:.4f}")
print(classification_report(y_test, km_pred, target_names=classes, digits=4, zero_division=0))
save_cm(
    confusion_matrix(y_test, km_pred),
    classes,
    f"K-Means Confusion Matrix (Acc={km_acc:.4f}, Silh={test_sil:.4f})",
    HERE / "kmeans_confusion_matrix.png",
)

# Supervised vs Unsupervised note:
# Unlike Logistic Regression and KNN, K-Means never sees class labels during training.
# It groups images only by feature distance, so flowers with similar colors or textures
# can share a cluster and multiple clusters can map to the same dominant class.

# %% 5. Compare all three Part B models on the same test set
logreg = joblib.load(MODELS / "image_logreg.joblib")
lr_acc = accuracy_score(y_test, logreg.predict(X_test))

print("\nPart B Test Accuracy Comparison:")
print(f"  Logistic Regression : {lr_acc:.4f}")
print(f"  KNN Classifier      : {knn_acc:.4f}")
print(f"  K-Means (mapped)    : {km_acc:.4f}")
