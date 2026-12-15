# Bonus 1 - Linear Regression from Scratch using NumPy Gradient Descent
# Compares our NumPy implementation against the saved scikit-learn LinearRegression pipeline.

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"

NUM_COLS = ["age", "bmi", "children"]
CAT_COLS = ["sex", "smoker", "region"]
FEATURES = NUM_COLS + CAT_COLS
LR_VALUES = [0.001, 0.01, 0.05, 0.1]
EPOCHS = 1000


def fit_linear_regression_gd(X, y, lr, epochs):
    # Initialize weights and bias at zero, then step opposite the MSE gradient
    n = len(y)
    w = np.zeros(X.shape[1])
    b = 0.0
    losses = []

    for _ in range(epochs):
        y_pred = X @ w + b
        err = y_pred - y
        mse = float(np.mean(err ** 2))
        losses.append(mse)

        dw = (2.0 / n) * (X.T @ err)
        db = (2.0 / n) * float(np.sum(err))
        w = w - lr * dw
        b = b - lr * db

    return w, b, losses


# %% 1. Load, deduplicate, and repeat the exact 70/15/15 split from train_linreg.py
df = pd.read_csv(HERE / "insurance.csv").drop_duplicates().reset_index(drop=True)
X = df[FEATURES]
y = df["charges"].to_numpy()

X_train_df, X_temp_df, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE
)
X_val_df, X_test_df, y_val, y_test = train_test_split(
    X_temp_df, y_temp, test_size=0.50, random_state=RANDOM_STATE
)

# %% 2. Fit encoder and StandardScaler on training data only (same preprocessing as train_linreg.py)
encoder = ColumnTransformer(
    [
        ("num", "passthrough", NUM_COLS),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_COLS),
    ]
)
scaler = StandardScaler()
X_train = scaler.fit_transform(encoder.fit_transform(X_train_df))
X_val = scaler.transform(encoder.transform(X_val_df))
X_test = scaler.transform(encoder.transform(X_test_df))

# %% 3. Tune learning rate on validation set only
best_lr, best_val_rmse, best_params = None, float("inf"), None
for lr in LR_VALUES:
    w, b, losses = fit_linear_regression_gd(X_train, y_train, lr=lr, epochs=EPOCHS)
    val_rmse = root_mean_squared_error(y_val, X_val @ w + b)
    print(f"lr={lr:<5} -> Val RMSE: {val_rmse:.2f} (final train MSE: {losses[-1]:,.1f})")
    if val_rmse < best_val_rmse:
        best_val_rmse = val_rmse
        best_lr = lr
        best_params = (w, b, losses)

w_best, b_best, best_losses = best_params
print(f"\nSelected lr={best_lr} (Val RMSE={best_val_rmse:.2f})")

fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(range(1, EPOCHS + 1), best_losses)
ax.set_title(f"NumPy Gradient Descent Training Loss (lr={best_lr})")
ax.set_xlabel("Epoch")
ax.set_ylabel("Mean Squared Error (MSE)")
fig.tight_layout()
fig.savefig(HERE / "bonus_gd_loss.png", dpi=120)
plt.close()

# %% 4. Single test-set evaluation and comparison vs scikit-learn LinearRegression
gd_pred = X_test @ w_best + b_best
sk_pipe = joblib.load(MODELS / "num_linreg.joblib")
sk_pred = sk_pipe.predict(X_test_df)

comp = pd.DataFrame(
    [
        {
            "Model": f"NumPy GD (lr={best_lr})",
            "MAE": mean_absolute_error(y_test, gd_pred),
            "RMSE": root_mean_squared_error(y_test, gd_pred),
            "R2": r2_score(y_test, gd_pred),
        },
        {
            "Model": "sklearn LinearRegression",
            "MAE": mean_absolute_error(y_test, sk_pred),
            "RMSE": root_mean_squared_error(y_test, sk_pred),
            "R2": r2_score(y_test, sk_pred),
        },
    ]
)
print("\nTest Set Comparison (n=201):\n", comp.to_string(index=False))
print(f"Max absolute prediction difference: {np.max(np.abs(gd_pred - sk_pred)):.6f}")
