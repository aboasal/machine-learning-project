# Part D - Streamlit GUI (loads pre-trained models without retraining)

from pathlib import Path
import sys

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from part_b_images.image_features import extract_features
from part_c_text.text_utils import clean_text

st.set_page_config(page_title="ML Course Project", layout="wide")
st.title("ML Course Project - Multi-Modal Predictor")


@st.cache_resource
def load(name):
    return joblib.load(MODELS / name)


tab_a, tab_b, tab_c = st.tabs(
    ["Part A: Numerical (Insurance)", "Part B: Images (Flowers)", "Part C: Text (SMS Spam)"]
)

# %% Tab A: Numerical Regression
with tab_a:
    st.subheader("Medical Insurance Cost Prediction")
    for k, v in [
        ("a_age", 30),
        ("a_bmi", 25.0),
        ("a_children", 0),
        ("a_sex", "male"),
        ("a_smoker", "no"),
        ("a_region", "northeast"),
    ]:
        st.session_state.setdefault(k, v)

    b1, b2 = st.columns(2)
    if b1.button("Test Case: Low-Risk Non-Smoker"):
        st.session_state["a_age"] = 24
        st.session_state["a_bmi"] = 22.4
        st.session_state["a_children"] = 0
        st.session_state["a_sex"] = "female"
        st.session_state["a_smoker"] = "no"
        st.session_state["a_region"] = "northwest"
    if b2.button("Test Case: High-Risk Smoker"):
        st.session_state["a_age"] = 48
        st.session_state["a_bmi"] = 33.8
        st.session_state["a_children"] = 2
        st.session_state["a_sex"] = "male"
        st.session_state["a_smoker"] = "yes"
        st.session_state["a_region"] = "southeast"

    col1, col2 = st.columns(2)
    age = col1.number_input("Age", min_value=18, max_value=100, step=1, key="a_age")
    bmi = col1.number_input("BMI", min_value=10.0, max_value=60.0, step=0.1, key="a_bmi")
    children = col1.number_input("Children", min_value=0, max_value=10, step=1, key="a_children")
    sex = col2.selectbox("Sex", ["male", "female"], key="a_sex")
    smoker = col2.selectbox("Smoker", ["no", "yes"], key="a_smoker")
    region = col2.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"], key="a_region")

    num_model_name = st.selectbox("Model", ["Linear Regression", "KNN Regressor"])
    if st.button("Predict Charges"):
        fname = "num_linreg.joblib" if num_model_name == "Linear Regression" else "num_knn.joblib"
        pipeline = load(fname)
        row = pd.DataFrame(
            [{"age": age, "bmi": bmi, "children": children, "sex": sex, "smoker": smoker, "region": region}]
        )
        pred = float(pipeline.predict(row)[0])
        st.metric(f"Predicted Annual Charges ({num_model_name})", f"${max(0.0, pred):,.2f}")

# %% Tab B: Image Classification
with tab_b:
    st.subheader("Flowers Recognition (5 Classes)")
    img_model_name = st.selectbox("Classifier", ["Logistic Regression", "KNN Classifier"])
    uploaded = st.file_uploader("Upload a flower image", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        st.image(pil_img, caption="Uploaded Image", width=320)

        if st.button("Classify Flower"):
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            feats = extract_features(img_bgr).reshape(1, -1)
            scaler = load("image_scaler.joblib")
            classes = load("image_classes.joblib")
            fname = "image_logreg.joblib" if img_model_name == "Logistic Regression" else "image_knn.joblib"
            model = load(fname)

            X_scaled = scaler.transform(feats)
            pred_idx = int(model.predict(X_scaled)[0])
            st.success(f"Predicted Class ({img_model_name}): {classes[pred_idx]}")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_scaled)[0]
                prob_df = pd.DataFrame({"Probability": probs}, index=classes)
                st.bar_chart(prob_df)

# %% Tab C: Text Classification
with tab_c:
    st.subheader("SMS Spam Detection")
    st.session_state.setdefault("c_sms", "")
    txt_model_name = st.selectbox("Text Classifier", ["Logistic Regression", "Linear SVM"])

    t1, t2 = st.columns(2)
    if t1.button("Test Case: Ham"):
        st.session_state["c_sms"] = "Hey, are we still meeting at the library around 4pm today?"
    if t2.button("Test Case: Spam"):
        st.session_state["c_sms"] = "URGENT! You have WON a FREE £1000 prize! Call 09061701461 now to claim!"

    sms_text = st.text_area(
        "Enter an SMS message",
        key="c_sms",
        height=130,
        placeholder="Type or paste a message...",
    )

    if st.button("Classify Message"):
        if not sms_text.strip():
            st.warning("Please enter a message first.")
        else:
            cleaned = clean_text(sms_text)
            vectorizer = load("text_vectorizer.joblib")
            fname = "text_logreg.joblib" if txt_model_name == "Logistic Regression" else "text_svm.joblib"
            model = load(fname)

            vec = vectorizer.transform([cleaned])
            pred = int(model.predict(vec)[0])
            label = "Spam" if pred == 1 else "Ham (Not Spam)"
            st.success(f"Prediction ({txt_model_name}): {label}")

            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(vec)[0][pred])
                st.write(f"Confidence: {prob * 100:.2f}%")
            else:
                margin = float(model.decision_function(vec)[0])
                st.write(f"Decision margin: {margin:+.4f} (positive = Spam, negative = Ham)")

            st.caption(f"Cleaned text: `{cleaned or '(empty after stopword removal)'}`")
