# Part A: Numerical Data (Regression)

**Owners:** Amr Ashour & Amr Adel

## Scope & Pipeline
- **Dataset:** Medical Insurance (`1,338` raw rows -> `1,337` after dropping 1 exact duplicate; `0` missing values).
- **Pipeline:** `70/15/15` split (`random_state=42`), `ColumnTransformer` (`OneHotEncoder(drop="first")`) + `StandardScaler` inside `sklearn.pipeline.Pipeline` (fit on training data only).
- **Models:** Linear Regression (`train_linreg.py`) and KNN Regressor (`train_knn.py`, tuned over `k` and `weights` on validation RMSE).

## How to Run
```bash
python part_a_numerical/train_linreg.py
python part_a_numerical/train_knn.py
```

## Final Test Metrics (`N=201`, `random_state=42`)
- **Linear Regression:** `MAE = $4,041.91`, `RMSE = $6,162.78`, `R² = 0.7774`
- **KNN Regressor (`k=3`, `uniform`):** `MAE = $3,270.54`, `RMSE = $5,451.26`, `R² = 0.8259`

## Expected `models/` Exports
- `models/num_linreg.joblib` (full preprocessing + Linear Regression `Pipeline`)
- `models/num_knn.joblib` (full preprocessing + KNN Regressor `Pipeline`)
