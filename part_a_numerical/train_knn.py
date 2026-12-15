# Part A - Numerical Regression: KNN Regressor Tuning, Evaluation & Comparison
# Owner: Amr Adel

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

NUM_COLS = ["age", "bmi", "children"]
CAT_COLS = ["sex", "smoker", "region"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "charges"
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 31]
WEIGHTS = ["uniform", "distance"]


def calc_metrics(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def make_pipeline(k, w):
    # Scale all encoded features so categorical indicators like smoker_yes have equal distance scale to numeric features.
    enc = ColumnTransformer(
        [
            ("num", "passthrough", NUM_COLS),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_COLS),
        ]
    )
    return Pipeline([("enc", enc), ("scale", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=k, weights=w))])


# %% 1. Load and deduplicate raw dataset (same cleaning as train_linreg.py)
df = pd.read_csv(HERE / "insurance.csv").drop_duplicates().reset_index(drop=True)

# %% 2. Repeat the exact 70/15/15 split used in train_linreg.py
X = df[FEATURES]
y = df[TARGET]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
)

# %% 3. Tune k and weights using the validation set only
results = []
best_pipe = None
best_cfg = None
best_rmse = float("inf")

for w in WEIGHTS:
    for k in K_VALUES:
        pipe = make_pipeline(k, w)
        pipe.fit(X_train, y_train)
        m = calc_metrics(y_val, pipe.predict(X_val))
        results.append({"k": k, "weights": w, **m})
        print(f"k={k:2d}, weights={w:<8s} -> Val MAE: {m['mae']:8.2f}, RMSE: {m['rmse']:8.2f}, R2: {m['r2']:.4f}")
        if m["rmse"] < best_rmse:
            best_rmse = m["rmse"]
            best_pipe = pipe
            best_cfg = (k, w)

print(f"\nBest KNN config: k={best_cfg[0]}, weights={best_cfg[1]} (Val RMSE={best_rmse:.2f})")

res_df = pd.DataFrame(results)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for w in WEIGHTS:
    sub = res_df[res_df["weights"] == w]
    ax.plot(sub["k"], sub["rmse"], marker="o", label=f"weights={w}")
ax.set_title("KNN Regressor Validation RMSE vs k")
ax.set_xlabel("k (n_neighbors)")
ax.set_ylabel("Validation RMSE")
ax.set_xticks(K_VALUES)
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "knn_tuning_curve.png", dpi=120)
plt.close()

# %% 4. Single evaluation on test set + Predicted vs Actual plot
knn_pred = best_pipe.predict(X_test)
knn_m = calc_metrics(y_test, knn_pred)
print(f"KNN Test -> MAE: {knn_m['mae']:.2f}, RMSE: {knn_m['rmse']:.2f}, R2: {knn_m['r2']:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(y_test, knn_pred, alpha=0.7, color="green", edgecolors="white", linewidth=0.5)
lo = min(y_test.min(), knn_pred.min())
hi = max(y_test.max(), knn_pred.max())
ax.plot([lo, hi], [lo, hi], "--", color="red", label="Ideal (y = x)")
ax.set_title(f"KNN Regressor (k={best_cfg[0]}, {best_cfg[1]}): Predicted vs Actual")
ax.set_xlabel("Actual Charges")
ax.set_ylabel("Predicted Charges")
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "pred_vs_actual_knn.png", dpi=120)
plt.close()

# %% 5. Short error analysis: smokers vs non-smokers
smoker_mask = X_test["smoker"] == "yes"
print("Test MAE (smokers)    :", round(mean_absolute_error(y_test[smoker_mask], knn_pred[smoker_mask]), 2))
print("Test MAE (non-smokers):", round(mean_absolute_error(y_test[~smoker_mask], knn_pred[~smoker_mask]), 2))

# %% 6. Compare against Linear Regression on the same test set
linreg_pipe = joblib.load(MODELS / "num_linreg.joblib")
lr_m = calc_metrics(y_test, linreg_pipe.predict(X_test))

comp = pd.DataFrame(
    [
        {"Model": "Linear Regression", "MAE": lr_m["mae"], "RMSE": lr_m["rmse"], "R2": lr_m["r2"]},
        {"Model": f"KNN (k={best_cfg[0]}, {best_cfg[1]})", "MAE": knn_m["mae"], "RMSE": knn_m["rmse"], "R2": knn_m["r2"]},
    ]
)
print("\nModel Comparison (Test Set):\n", comp.to_string(index=False))

# %% 7. Save full KNN pipeline
joblib.dump(best_pipe, MODELS / "num_knn.joblib")
print("Saved:", MODELS / "num_knn.joblib")
