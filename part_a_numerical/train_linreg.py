# Part A - Numerical Regression: EDA, Preprocessing, and Linear Regression
# Owner: Amr Ashour

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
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


def calc_metrics(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


# %% 1. Load raw dataset
df = pd.read_csv(HERE / "insurance.csv")

# %% 2. Exploratory Data Analysis (EDA)
print("Shape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nSummary statistics:\n", df.describe(include="all"))
print("\nMissing values:", int(df.isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.ravel(), NUM_COLS + [TARGET]):
    ax.hist(df[col], bins=25, edgecolor="black")
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(HERE / "eda_histograms.png", dpi=120)
plt.close()

# Encode categoricals temporarily just so we can inspect correlations with charges
corr = pd.get_dummies(df, drop_first=True, dtype=float).corr()
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation Heatmap (Encoded Features & Charges)")
fig.tight_layout()
fig.savefig(HERE / "eda_correlation.png", dpi=120)
plt.close()

# %% 3. Clean data
# Drop exact duplicate rows so identical records cannot appear in both train and test.
# No imputation is applied because the dataset has 0 missing values.
df = df.drop_duplicates().reset_index(drop=True)
print("Rows after dropping duplicates:", len(df))

# %% 4. Split 70/15/15 (train / validation / test)
# train_knn.py repeats this exact same split with RANDOM_STATE = 42 for fair comparison.
X = df[FEATURES]
y = df[TARGET]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
)
print(f"Split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")

# %% 5. Build preprocessing + Linear Regression pipeline
# Encoding first and scaling all features together inside Pipeline fits on train only
# and keeps all features on the same scale (matching train_knn.py).
encoder = ColumnTransformer(
    [
        ("num", "passthrough", NUM_COLS),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), CAT_COLS),
    ]
)
pipeline = Pipeline([("enc", encoder), ("scale", StandardScaler()), ("model", LinearRegression())])

# %% 6. Fit on train and check validation metrics
# Linear Regression has no real hyperparameter to tune; Part A tuning is done on k in KNN.
pipeline.fit(X_train, y_train)
val_m = calc_metrics(y_val, pipeline.predict(X_val))
print(f"Validation -> MAE: {val_m['mae']:.2f}, RMSE: {val_m['rmse']:.2f}, R2: {val_m['r2']:.4f}")

# %% 7. Single evaluation on test set + Predicted vs Actual plot
y_pred = pipeline.predict(X_test)
test_m = calc_metrics(y_test, y_pred)
print(f"Test       -> MAE: {test_m['mae']:.2f}, RMSE: {test_m['rmse']:.2f}, R2: {test_m['r2']:.4f}")

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(y_test, y_pred, alpha=0.7, edgecolors="white", linewidth=0.5)
lo = min(y_test.min(), y_pred.min())
hi = max(y_test.max(), y_pred.max())
ax.plot([lo, hi], [lo, hi], "--", color="red", label="Ideal (y = x)")
ax.set_title("Linear Regression: Predicted vs Actual (Test Set)")
ax.set_xlabel("Actual Charges")
ax.set_ylabel("Predicted Charges")
ax.legend()
fig.tight_layout()
fig.savefig(HERE / "pred_vs_actual_linreg.png", dpi=120)
plt.close()

# %% 8. Save full pipeline
joblib.dump(pipeline, MODELS / "num_linreg.joblib")
print("Saved:", MODELS / "num_linreg.joblib")
