from pathlib import Path
import sys
from typing import Any, Callable, Optional

import joblib
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from part_a_numerical.num_preprocess import transform_features
from part_b_images.image_features import extract_flower_features
from part_c_text.text_utils import clean_text

MODELS_DIR = PROJECT_ROOT / "models"

ARTIFACT_SPECS = {
    "part_a": {
        "title": "Part A — Numerical (Medical Insurance)",
        "preprocessors": ["num_scaler.joblib", "num_encoders.joblib"],
        "models": {
            "Linear Regression": "num_linreg.joblib",
            "KNN Regressor": "num_knn.joblib",
        },
    },
    "part_b": {
        "title": "Part B — Images (Flowers Recognition)",
        "preprocessors": ["image_scaler.joblib", "image_classes.joblib"],
        "models": {
            "Logistic Regression": "image_logreg.joblib",
            "KNN Classifier": "image_knn.joblib",
        },
    },
    "part_c": {
        "title": "Part C — Text (SMS Spam Detection)",
        "preprocessors": ["text_vectorizer.joblib"],
        "models": {
            "Logistic Regression": "text_logreg.joblib",
            "Linear SVM": "text_svm.joblib",
        },
    },
}

_ARTIFACT_CACHE: dict[str, Any] = {}


def clear_artifact_cache() -> None:
    _ARTIFACT_CACHE.clear()


def load_artifact(
    filename: str,
    models_dir: Path = MODELS_DIR,
    loader: Optional[Callable[[str], Any]] = None,
) -> Any:
    path = Path(models_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")

    key = str(path.resolve())
    if loader is not None:
        return loader(key)

    if key not in _ARTIFACT_CACHE:
        _ARTIFACT_CACHE[key] = joblib.load(path)
    return _ARTIFACT_CACHE[key]


def get_available_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, dict]:
    base = Path(models_dir)
    summary: dict[str, dict] = {}
    for part_key, spec in ARTIFACT_SPECS.items():
        prep_present = [f for f in spec["preprocessors"] if (base / f).is_file()]
        prep_missing = [f for f in spec["preprocessors"] if not (base / f).is_file()]
        models_present = {
            name: fname
            for name, fname in spec["models"].items()
            if (base / fname).is_file()
        }
        models_missing = {
            name: fname
            for name, fname in spec["models"].items()
            if not (base / fname).is_file()
        }
        available_models = list(models_present.keys())
        missing_all = prep_missing + list(models_missing.values())
        ready = len(prep_missing) == 0 and len(available_models) > 0
        summary[part_key] = {
            "title": spec["title"],
            "preprocessors_present": prep_present,
            "preprocessors_missing": prep_missing,
            "models_present": models_present,
            "models_missing": models_missing,
            "available_models": available_models,
            "missing_all": missing_all,
            "ready": ready,
        }
    return summary


def predict_insurance(
    age: int,
    sex: str,
    bmi: float,
    children: int,
    smoker: str,
    region: str,
    model_name: str = "Linear Regression",
    models_dir: Path = MODELS_DIR,
    loader: Optional[Callable[[str], Any]] = None,
) -> dict[str, Any]:
    if age <= 0:
        raise ValueError("Age must be greater than 0.")
    if bmi <= 0:
        raise ValueError("BMI must be greater than 0.")
    if children < 0:
        raise ValueError("Children cannot be negative.")

    model_map = ARTIFACT_SPECS["part_a"]["models"]
    if model_name not in model_map:
        raise ValueError(f"Unsupported Part A model: {model_name}")

    encoders = load_artifact("num_encoders.joblib", models_dir=models_dir, loader=loader)
    scaler = load_artifact("num_scaler.joblib", models_dir=models_dir, loader=loader)
    model = load_artifact(model_map[model_name], models_dir=models_dir, loader=loader)

    row = {
        "age": int(age),
        "sex": str(sex),
        "bmi": float(bmi),
        "children": int(children),
        "smoker": str(smoker),
        "region": str(region),
    }
    raw_vec = transform_features(row, encoders)
    scaled_vec = scaler.transform(raw_vec)
    pred = float(model.predict(scaled_vec)[0])
    return {
        "predicted_charges": pred,
        "display_charges": max(0.0, pred),
        "is_negative": pred < 0.0,
        "model_name": model_name,
    }


def predict_flower(
    image_input: Any,
    model_name: str = "Logistic Regression",
    models_dir: Path = MODELS_DIR,
    loader: Optional[Callable[[str], Any]] = None,
) -> dict[str, Any]:
    model_map = ARTIFACT_SPECS["part_b"]["models"]
    if model_name not in model_map:
        raise ValueError(f"Unsupported Part B model: {model_name}")

    scaler = load_artifact("image_scaler.joblib", models_dir=models_dir, loader=loader)
    classes = load_artifact("image_classes.joblib", models_dir=models_dir, loader=loader)
    model = load_artifact(model_map[model_name], models_dir=models_dir, loader=loader)

    if isinstance(image_input, Image.Image):
        img_rgb = np.asarray(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        img_rgb = image_input
    else:
        raise TypeError("image_input must be a PIL.Image.Image or RGB numpy.ndarray.")

    features = extract_flower_features(
        img_rgb, img_size=(128, 128), bins=32, is_rgb=True
    )
    scaled_vec = scaler.transform(features.reshape(1, -1))
    pred_idx = int(model.predict(scaled_vec)[0])
    predicted_class = str(classes[pred_idx])

    probabilities = None
    confidence = None
    if hasattr(model, "predict_proba"):
        proba_arr = model.predict_proba(scaled_vec)[0]
        pairs = sorted(
            ((str(classes[i]), float(p)) for i, p in enumerate(proba_arr)),
            key=lambda item: item[1],
            reverse=True,
        )
        probabilities = dict(pairs)
        confidence = probabilities[predicted_class]

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities,
        "model_name": model_name,
    }


def predict_sms(
    raw_text: str,
    model_name: str = "Logistic Regression",
    models_dir: Path = MODELS_DIR,
    loader: Optional[Callable[[str], Any]] = None,
) -> dict[str, Any]:
    if raw_text is None or not str(raw_text).strip():
        raise ValueError("Please enter a non-empty SMS message.")

    model_map = ARTIFACT_SPECS["part_c"]["models"]
    if model_name not in model_map:
        raise ValueError(f"Unsupported Part C model: {model_name}")

    vectorizer = load_artifact("text_vectorizer.joblib", models_dir=models_dir, loader=loader)
    model = load_artifact(model_map[model_name], models_dir=models_dir, loader=loader)

    cleaned = clean_text(raw_text)
    vec = vectorizer.transform([cleaned])
    pred_idx = int(model.predict(vec)[0])
    label = "Spam" if pred_idx == 1 else "Ham (Not Spam)"

    probabilities = None
    confidence = None
    decision_margin = None
    if hasattr(model, "predict_proba"):
        proba_arr = model.predict_proba(vec)[0]
        probabilities = {
            "Ham (Not Spam)": float(proba_arr[0]),
            "Spam": float(proba_arr[1]),
        }
        confidence = float(proba_arr[pred_idx])
    elif hasattr(model, "decision_function"):
        decision_margin = float(model.decision_function(vec)[0])

    return {
        "label": label,
        "is_spam": pred_idx == 1,
        "cleaned_text": cleaned,
        "confidence": confidence,
        "probabilities": probabilities,
        "decision_margin": decision_margin,
        "model_name": model_name,
    }


def run_cli_smoke_test(models_dir: Path = MODELS_DIR) -> None:
    status = get_available_artifacts(models_dir=models_dir)
    print("=== Part D GUI Inference Smoke Test ===")
    for part_key, info in status.items():
        print(
            f"  {info['title']} | ready={info['ready']} | "
            f"models={info['available_models']} | missing={info['missing_all']}"
        )

    if status["part_a"]["ready"]:
        print("\n[Part A] Medical Insurance Predictions:")
        for mname in status["part_a"]["available_models"]:
            res = predict_insurance(
                age=38,
                sex="male",
                bmi=29.5,
                children=1,
                smoker="yes",
                region="southeast",
                model_name=mname,
                models_dir=models_dir,
            )
            print(f"  - {mname:<20s}: ${res['predicted_charges']:,.2f}")

    if status["part_b"]["ready"]:
        print("\n[Part B] Flowers Recognition Predictions:")
        flowers_dir = PROJECT_ROOT / "flowers" / "sunflower"
        sample_files = sorted(flowers_dir.glob("*")) if flowers_dir.is_dir() else []
        if sample_files:
            pil_img = Image.open(sample_files[0])
            source_name = sample_files[0].name
        else:
            arr = np.full((128, 128, 3), fill_value=200, dtype=np.uint8)
            pil_img = Image.fromarray(arr, mode="RGB")
            source_name = "synthetic_rgb"
        for mname in status["part_b"]["available_models"]:
            res = predict_flower(pil_img, model_name=mname, models_dir=models_dir)
            conf_str = f"{res['confidence']:.4f}" if res["confidence"] is not None else "N/A"
            print(
                f"  - {mname:<20s}: {res['predicted_class']} (conf={conf_str}, img={source_name})"
            )

    if status["part_c"]["ready"]:
        print("\n[Part C] SMS Spam Detection Predictions:")
        test_msgs = [
            "Hey, are we still meeting after the lecture at 4pm?",
            "URGENT! You have WON a FREE £1000 prize! Call 09061701461 now!",
        ]
        for msg in test_msgs:
            for mname in status["part_c"]["available_models"]:
                res = predict_sms(msg, model_name=mname, models_dir=models_dir)
                score_str = (
                    f"conf={res['confidence']:.4f}"
                    if res["confidence"] is not None
                    else f"margin={res['decision_margin']:.4f}"
                )
                print(
                    f"  - {mname:<20s}: {res['label']:<14s} ({score_str}) | {msg[:42]}"
                )


if __name__ == "__main__":
    run_cli_smoke_test()
