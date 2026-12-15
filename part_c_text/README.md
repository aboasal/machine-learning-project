# Part C: Text Data (Classification)

**Owners:** Omar Mohamed & Yasser

## Scope & Pipeline
- **Dataset:** SMS Spam Collection (`5,572` raw messages -> `5,169` after removing `403` duplicates; `0` missing values).
- **Pipeline:** Text cleaning (lowercasing, removing HTML tags, digits, punctuation, and English stopwords), stratified `70/15/15` split (`random_state=42`), train-only `TfidfVectorizer(max_features=5000)`.
- **Models:** Logistic Regression (`train_logreg.py`) and Linear SVM (`train_svm.py`), both tuned on the validation set by Spam F1-score.

## How to Run
```bash
python part_c_text/train_logreg.py
python part_c_text/train_svm.py
```

## Final Test Metrics (`N=776`, `random_state=42`)
- **Logistic Regression (`C=100`):** Accuracy `98.32%`, Spam Precision `0.9885`, Spam Recall `0.8776`, Spam F1 `0.9297`
- **Linear SVM (`LinearSVC`, `C=5`):** Accuracy `98.32%`, Spam Precision `0.9775`, Spam Recall `0.8878`, Spam F1 `0.9305`

## Expected `models/` Exports
- `models/text_logreg.joblib`
- `models/text_svm.joblib`
- `models/text_vectorizer.joblib`
