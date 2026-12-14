# Part B - Image Classification: Preprocessing, Splits & Logistic Regression
# Owner: Abo Asal

from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from image_features import IMG_SIZE, extract_features

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FLOWERS_DIR = ROOT / "flowers"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
C_VALUES = [0.001, 0.01, 0.1, 1, 10]


def save_cm(cm, classes, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close()


# %% 1. Load images and extract HSV color histogram features
classes = sorted(d.name for d in FLOWERS_DIR.iterdir() if d.is_dir())
X_list, y_list, sizes = [], [], []
counts = {}

for idx, cname in enumerate(classes):
    n_valid = 0
    for img_path in sorted((FLOWERS_DIR / cname).iterdir()):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        sizes.append(img.shape[:2])
        X_list.append(extract_features(img))
        y_list.append(idx)
        n_valid += 1
    counts[cname] = n_valid

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.int64)
sizes_arr = np.array(sizes)

# %% 2. Dataset inspection
print("Classes & counts:", counts)
print(
    f"Original sizes (H, W) -> min: {tuple(sizes_arr.min(axis=0))}, "
    f"median: {tuple(np.median(sizes_arr, axis=0).astype(int))}, "
    f"max: {tuple(sizes_arr.max(axis=0))}"
)
print("Resized size:", IMG_SIZE)
print("Feature matrix shape:", X.shape)

# %% 3. Stratified 70/15/15 split and train-only scaling
# Stratification keeps every flower class balanced across train, validation, and test.
X_train_raw, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)

# Fit StandardScaler on train only so validation/test statistics never leak into training.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_val = scaler.transform(X_val_raw)
X_test = scaler.transform(X_test_raw)
print(f"Split sizes -> train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}")

# Save splits for train_knn_kmeans.py so all Part B models share identical splits
np.savez_compressed(
    HERE / "flowers_splits.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test,
    classes=np.array(classes),
)

# %% 4. Tune Logistic Regression regularization C on validation set
val_accs = []
best_model, best_c, best_acc = None, None, -1.0

for c in C_VALUES:
    model = LogisticRegression(C=c, max_iter=2000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_val, model.predict(X_val))
    val_accs.append(acc)
    print(f"C={c:<6} -> Val Accuracy: {acc:.4f}")
    if acc > best_acc:
        best_acc, best_c, best_model = acc, c, model

print(f"\nBest C={best_c} (Val Accuracy={best_acc:.4f})")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(C_VALUES, val_accs, marker="o")
ax.set_xscale("log")
ax.set_title("Image Logistic Regression Tuning (Validation Set)")
ax.set_xlabel("C (log scale)")
ax.set_ylabel("Validation Accuracy")
fig.tight_layout()
fig.savefig(HERE / "logreg_tuning_curve.png", dpi=120)
plt.close()

# %% 5. Single evaluation on test set
y_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(classification_report(y_test, y_pred, target_names=classes, digits=4))

cm = confusion_matrix(y_test, y_pred)
save_cm(
    cm,
    classes,
    f"LogReg Confusion Matrix (C={best_c}, Acc={test_acc:.4f})",
    HERE / "logreg_confusion_matrix.png",
)

# %% 6. Save model, scaler, and class list for GUI and model comparison
joblib.dump(best_model, MODELS / "image_logreg.joblib")
joblib.dump(scaler, MODELS / "image_scaler.joblib")
joblib.dump(classes, MODELS / "image_classes.joblib")
print("Saved image_logreg.joblib, image_scaler.joblib, image_classes.joblib")
