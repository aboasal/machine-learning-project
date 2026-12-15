# Shared Serialized Models (`models/`)

All parts save their trained scikit-learn models, scalers, vectorizers, and class lists here using `joblib` so the Part D GUI (`gui/app.py`) can load them directly without retraining.

Note: `num_linreg.joblib` and `num_knn.joblib` are full `sklearn.pipeline.Pipeline` objects (containing the encoder and `StandardScaler`), so separate `num_scaler.joblib` and `num_encoders.joblib` files are no longer needed.

| Part | Expected Files |
| :--- | :--- |
| **Part A (Numerical)** | `num_linreg.joblib`, `num_knn.joblib` |
| **Part B (Images — LogReg)** | `image_logreg.joblib`, `image_scaler.joblib`, `image_classes.joblib` |
| **Part B (Images — KNN)** | `image_knn.joblib` |
| **Part C (Text)** | `text_logreg.joblib`, `text_svm.joblib`, `text_vectorizer.joblib` |
