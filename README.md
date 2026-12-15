# Machine Learning Course Project

End-to-end machine learning project covering regression on numerical data, classification and clustering on images, classification on text, and a unified Streamlit prediction GUI.

## Repository Structure

```text
machine-learning-project/
├── README.md                  # Setup instructions, dataset links, and run guide
├── requirements.txt           # Core Python dependencies
├── .gitignore                 # Excludes venvs, caches, IDE files, and raw datasets
├── part_a_numerical/          # Part A: Numerical Regression (Amr Ashour & Amr Adel)
├── part_b_images/             # Part B: Image Classification & Clustering (Abo Asal & Abdelrahman)
├── part_c_text/               # Part C: Text Classification (Omar Mohamed & Yasser)
├── gui/                       # Part D: Streamlit prediction GUI loading serialized models
├── models/                    # Shared serialized models and preprocessors (.joblib)
└── report/                    # Report drafts, metric logs, plots, and GUI screenshots
```

## Setup Instructions

1. Clone the repository and enter the project directory:
   ```bash
   git clone https://github.com/aboasal/machine-learning-project.git
   cd machine-learning-project
   ```
2. (Optional) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Datasets

Large raw image folders are excluded from Git via `.gitignore` and must be placed locally before re-running Part B training:

- **Part A (Numerical Regression):** [Medical Insurance Cost Dataset (Kaggle)](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset) — `part_a_numerical/insurance.csv` (`1,338` raw rows).
- **Part B (Images — Flowers Recognition):** [Flowers Dataset (Kaggle)](https://www.kaggle.com/datasets/imsparsh/flowers-dataset) — place the 5 labeled `train/` class folders (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`; `2,746` total images) under `flowers/` in the repository root.
- **Part C (Text Classification):** [SMS Spam Collection Dataset (Kaggle / UCI)](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) — `part_c_text/spam.csv` (`5,572` raw messages).

## How to Run

### Part A — Numerical Data (Regression)
1. Run EDA, preprocessing, splitting, and Linear Regression (Amr Ashour):
   ```bash
   python part_a_numerical/train_linreg.py
   ```
2. Run KNN Regressor tuning, evaluation, and comparison (Amr Adel):
   ```bash
   python part_a_numerical/train_knn.py
   ```

### Part B — Image Data (Classification & Clustering)
1. Ensure the raw Flowers Recognition images are placed under `flowers/<class_name>/`.
2. Run preprocessing, HSV feature extraction, and Logistic Regression (Abo Asal):
   ```bash
   python part_b_images/train_logreg.py
   ```
3. Run KNN Classifier, K-Means clustering, and comparison (Abdelrahman):
   ```bash
   python part_b_images/train_knn_kmeans.py
   ```

### Part C — Text Data (Classification)
1. Run text cleaning, stratified splitting, TF-IDF vectorization, and Logistic Regression (Omar Mohamed):
   ```bash
   python part_c_text/train_logreg.py
   ```
2. Run Linear SVM tuning, evaluation, and comparison (Yasser):
   ```bash
   python part_c_text/train_svm.py
   ```

### Part D — GUI (Mandatory)
All trained models and preprocessors are loaded directly from `models/` via `joblib` (never retrained inside the GUI).

Launch the 3-tab Streamlit web interface:
```bash
streamlit run gui/app.py
```

### Bonus Tasks (Optional)
Standalone scripts that keep the core pipelines and saved `models/` untouched:
1. Part A — Linear Regression from scratch (NumPy batch gradient descent vs. scikit-learn):
   ```bash
   python part_a_numerical/bonus_linreg_scratch.py
   ```
2. Part B — Soft Voting ensemble (Logistic Regression + KNN vs. both base models):
   ```bash
   python part_b_images/bonus_voting.py
   ```

## Team Ownership & Shared `models/` Contract

All trained models and preprocessors are serialized with `joblib` into `models/`:

| Part | Owners | Files in `models/` |
| :--- | :--- | :--- |
| **Part A (Numerical)** | Amr Ashour & Amr Adel | `num_linreg.joblib`, `num_knn.joblib` *(full `Pipeline` objects with encoder + `StandardScaler`)* |
| **Part B (Images — Preprocessing & LogReg)** | Abo Asal | `image_logreg.joblib`, `image_scaler.joblib`, `image_classes.joblib` |
| **Part B (Images — KNN & K-Means)** | Abdelrahman | `image_knn.joblib` |
| **Part C (Text)** | Omar Mohamed & Yasser | `text_logreg.joblib`, `text_svm.joblib`, `text_vectorizer.joblib` |
