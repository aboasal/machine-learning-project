# Part B: Image Data (Classification & Clustering)

**Owners:** Abo Asal & Abdelrahman

## Dataset
- **Classes:** 5 flower species (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`) — `2,746` valid images total.
- **Expected Local Path:** `flowers/` in the repository root (ignored by `.gitignore`).

## Feature Pipeline (`512-D`)
- Resize to `64×64` (`INTER_AREA`) → normalize pixels to `[0, 1]` (`/ 255.0`) → convert BGR to HSV → `8×8×8` joint HSV color histogram (`512` bins) with sum + square-root normalization → train-only `StandardScaler`.

## How to Run
```bash
python part_b_images/train_logreg.py
python part_b_images/train_knn_kmeans.py
```

## Final Test Metrics (`N=412`, `random_state=42`)
- **Logistic Regression (`C=0.01`):** Accuracy `62.62%`, Macro F1 `0.6245`, Weighted F1 `0.6233`
- **KNN Classifier (`k=15`, `distance`):** Accuracy `55.58%`, Macro F1 `0.5513`, Weighted F1 `0.5534`
- **K-Means (`K=5`, train-mapped):** Accuracy `31.80%`, Train Silhouette `0.0101`, Test Silhouette `0.0068`, Macro F1 `0.2805`

## Expected `models/` Exports
- `models/image_logreg.joblib`
- `models/image_knn.joblib`
- `models/image_scaler.joblib`
- `models/image_classes.joblib`
