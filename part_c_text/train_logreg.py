# Part C - Text Classification: EDA, Cleaning, TF-IDF & Logistic Regression
# Owner: Omar Mohamed

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from text_utils import CLASSES, clean_text

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
C_VALUES = [0.01, 0.1, 1, 10, 100]

# %% 1. Load raw SMS dataset
raw = pd.read_csv(HERE / "spam.csv", encoding="latin-1")
df = raw[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"}).copy()
df["label"] = df["label"].str.strip().str.lower()

# %% 2. Exploratory Data Analysis (EDA)
counts = df["label"].value_counts()
pcts = df["label"].value_counts(normalize=True) * 100
print("Raw rows:", len(df))
for cls in CLASSES:
    print(f"  {cls:<4s}: {counts[cls]} ({pcts[cls]:.2f}%)")
print("Missing values:\n", df.isna().sum())
print("Duplicate rows:", int(df.duplicated(subset=["label", "message"]).sum()))
print("Average message length (chars):", round(df["message"].str.len().mean(), 1))

fig, ax = plt.subplots(figsize=(5.5, 4.2))
ax.bar(CLASSES, [counts["ham"], counts["spam"]], color=["steelblue", "darkorange"], edgecolor="black")
ax.set_title("SMS Spam Collection Class Distribution (Raw)")
ax.set_ylabel("Number of Messages")
fig.tight_layout()
fig.savefig(HERE / "class_distribution.png", dpi=120)
plt.close()

# %% 3. Clean data and text
# Drop duplicate messages so the same SMS cannot appear in both train and test.
df = df.dropna().drop_duplicates(subset=["label", "message"]).reset_index(drop=True)
y = df["label"].map({"ham": 0, "spam": 1}).to_numpy()
raw_texts = df["message"].to_numpy()
cleaned_texts = [clean_text(m) for m in raw_texts]

# %% 4. Show 3 raw -> cleaned examples
print("\nSample cleaned messages:")
for i in [0, 2, 5]:
    print(f"  [{df['label'].iloc[i]}] RAW  : {raw_texts[i][:70]}")
    print(f"        CLEAN: {cleaned_texts[i][:70]}")

# %% 5. Stratified 70/15/15 split (keep raw test texts for error analysis)
X_train_txt, X_temp_txt, _, test_temp_raw, y_train, y_temp = train_test_split(
    cleaned_texts, raw_texts, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
X_val_txt, X_test_txt, _, test_texts, y_val, y_test = train_test_split(
    X_temp_txt, test_temp_raw, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)
print(f"\nSplit sizes -> train: {len(y_train)}, val: {len(y_val)}, test: {len(y_test)}")

# %% 6. TF-IDF vectorization (fit on train only so val/test words do not leak)
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(X_train_txt)
X_val = vectorizer.transform(X_val_txt)
X_test = vectorizer.transform(X_test_txt)
print("Vocabulary size:", len(vectorizer.vocabulary_))

# %% 7. Save handoff splits for train_svm.py
joblib.dump(
    {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "test_texts": test_texts,
    },
    HERE / "sms_splits.joblib",
)

# %% 8. Tune Logistic Regression on validation set
# Only ~13% of messages are spam, so accuracy alone is misleading; select by validation spam F1.
val_f1s = []
best_model, best_c, best_f1 = None, None, -1.0

for c in C_VALUES:
    model = LogisticRegression(C=c, max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    spam_f1 = f1_score(y_val, val_pred, pos_label=1)
    val_f1s.append(spam_f1)
    print(f"C={c:<5} -> Val Acc: {accuracy_score(y_val, val_pred):.4f}, Val Spam F1: {spam_f1:.4f}")
    if spam_f1 > best_f1:
        best_f1, best_c, best_model = spam_f1, c, model

print(f"\nBest C={best_c} (Val Spam F1={best_f1:.4f})")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot(C_VALUES, val_f1s, marker="o")
ax.set_xscale("log")
ax.set_title("Text Logistic Regression Tuning (Validation Spam F1)")
ax.set_xlabel("C (log scale)")
ax.set_ylabel("Validation Spam F1")
fig.tight_layout()
fig.savefig(HERE / "logreg_tuning_curve.png", dpi=120)
plt.close()

# %% 9. Single evaluation on test set + error analysis
y_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4))

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
ax.set_title(f"Text LogReg Confusion Matrix (C={best_c}, Acc={test_acc:.4f})")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
fig.tight_layout()
fig.savefig(HERE / "logreg_confusion_matrix.png", dpi=120)
plt.close()

errors = [(CLASSES[yt], CLASSES[yp], txt) for yt, yp, txt in zip(y_test, y_pred, test_texts) if yt != yp]
print(f"Sample misclassified messages ({len(errors)} total):")
for yt, yp, txt in errors[:5]:
    print(f"  True={yt:<4s} Pred={yp:<4s} | {str(txt)[:90]}")

# %% 10. Save model and vectorizer
joblib.dump(best_model, MODELS / "text_logreg.joblib")
joblib.dump(vectorizer, MODELS / "text_vectorizer.joblib")
print("Saved text_logreg.joblib and text_vectorizer.joblib")
