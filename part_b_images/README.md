# Part B: Image Data (Classification & Clustering)

**Owners:** Abo Asal & Abdelrahman

## Dataset
- **Classes:** 5 flower species (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`) — `2,746` valid images total.
- **Expected Local Path:** `flowers/` in the repository root (ignored by `.gitignore`).

## Feature Pipeline (`660-D`)
- Resize to `128×128` → global 1D Hellinger HSV (`96`) + 50% center-crop 1D Hellinger HSV (`96`) + compact `[6, 6, 4]` joint 3D Hellinger HSV (`144`) + `64×64` grayscale OpenCV HOG (`324`), followed by train-only `StandardScaler`.
- Feature-level L1/Hellinger + L2-Hys HOG + `StandardScaler` normalization is used instead of pre-scaling raw pixels because OpenCV's HSV conversion and HOG gradient routines require `uint8` (`0–255`) pixel inputs.

## How to Run
```bash
python -m part_b_images.train_logreg
python -m part_b_images.train_knn_kmeans
```

## Final Test Metrics (`N=412`, `random_state=42`)
- **Logistic Regression (`C=0.005`):** Accuracy `67.23%`, Macro F1 `0.6735`
- **KNN Classifier (`k=9`, `distance`, `manhattan`):** Accuracy `59.47%`, Macro F1 `0.5799`
- **K-Means (`K=5`, train-mapped):** Accuracy `36.65%`, Test Silhouette `0.0159`, Macro F1 `0.3177`

## Expected `models/` Exports
- `models/image_logreg.joblib`
- `models/image_knn.joblib`
- `models/image_scaler.joblib`
- `models/image_classes.joblib`
