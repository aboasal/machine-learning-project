import html
from pathlib import Path
import sys

import joblib
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.predict import (
    MODELS_DIR,
    get_available_artifacts,
    predict_flower,
    predict_insurance,
    predict_sms,
)

SAMPLE_HAM_TEXT = "Hey, are we still meeting at the library around 4pm today?"
SAMPLE_SPAM_TEXT = (
    "URGENT! You have WON a FREE £1000 cash prize! "
    "Call 09061701461 now to claim your reward."
)

PART_A_PRESETS = {
    "young_non_smoker": {
        "age": 24,
        "bmi": 22.4,
        "children": 0,
        "sex": "female",
        "smoker": "no",
        "region": "northwest",
    },
    "high_risk_smoker": {
        "age": 48,
        "bmi": 33.8,
        "children": 2,
        "sex": "male",
        "smoker": "yes",
        "region": "southeast",
    },
}

FLOWER_EMOJIS = {
    "daisy": "🌼",
    "dandelion": "🌾",
    "rose": "🌹",
    "sunflower": "🌻",
    "tulip": "🌷",
}

BENCHMARK_ROWS = [
    {
        "Part": "Part A — Numerical",
        "Model": "Linear Regression (fit_intercept=True)",
        "Type": "Supervised Regression",
        "Split (Test N)": "201 patients",
        "Primary Test Metric": "R² = 0.7774 | RMSE = $6,162.78",
        "Secondary / Trade-off": "MAE = $4,041.91",
    },
    {
        "Part": "Part A — Numerical",
        "Model": "KNN Regressor (k=3, uniform)",
        "Type": "Supervised Regression",
        "Split (Test N)": "201 patients",
        "Primary Test Metric": "R² = 0.8259 | RMSE = $5,451.26 (Winner)",
        "Secondary / Trade-off": "MAE = $3,270.54 (-19.1% MAE vs OLS)",
    },
    {
        "Part": "Part B — Images",
        "Model": "Logistic Regression (C=0.005, 660-D HSV+HOG)",
        "Type": "Supervised Classification",
        "Split (Test N)": "412 images",
        "Primary Test Metric": "Accuracy = 67.23% (Winner)",
        "Secondary / Trade-off": "Macro F1 = 0.6735 | Weighted F1 = 0.6739",
    },
    {
        "Part": "Part B — Images",
        "Model": "KNN Classifier (k=9, distance, manhattan)",
        "Type": "Supervised Classification",
        "Split (Test N)": "412 images",
        "Primary Test Metric": "Accuracy = 59.47%",
        "Secondary / Trade-off": "Macro F1 = 0.5799 | Weighted F1 = 0.5851",
    },
    {
        "Part": "Part B — Images",
        "Model": "K-Means (K=5, train-mapped clusters)",
        "Type": "Unsupervised Clustering",
        "Split (Test N)": "412 images",
        "Primary Test Metric": "Post-Map Acc = 36.65% | Test Silhouette = 0.0159",
        "Secondary / Trade-off": "Macro F1 = 0.3177 | Weighted F1 = 0.3310 (2 clusters -> dandelion)",
    },
    {
        "Part": "Part C — Text",
        "Model": "Logistic Regression (C=100.0, TF-IDF max_features=5000 cap)",
        "Type": "Supervised Classification",
        "Split (Test N)": "776 messages",
        "Primary Test Metric": "Accuracy = 98.32% | Spam F1 = 0.9297",
        "Secondary / Trade-off": "Precision = 98.85% (1 FP) | Recall = 87.76% (12 FN)",
    },
    {
        "Part": "Part C — Text",
        "Model": "Linear SVM (LinearSVC, C=5.0, None)",
        "Type": "Supervised Classification",
        "Split (Test N)": "776 messages",
        "Primary Test Metric": "Accuracy = 98.32% | Spam F1 = 0.9305 (Slight edge)",
        "Secondary / Trade-off": "Precision = 97.75% (2 FP) | Recall = 88.78% (11 FN)",
    },
]

PLOT_GALLERY_GROUPS = [
    (
        "Part A — Medical Insurance Regression Plots",
        [
            ("part_a_numerical/eda_histograms.png", "EDA: Numerical & Target Distributions"),
            ("part_a_numerical/eda_correlation.png", "EDA: Encoded Feature Correlation Heatmap"),
            ("part_a_numerical/knn_tuning_curve.png", "KNN Regressor Validation Tuning Curve"),
            ("part_a_numerical/pred_vs_actual_linreg.png", "Linear Regression: Predicted vs. Actual"),
            ("part_a_numerical/pred_vs_actual_knn.png", "KNN Regressor: Predicted vs. Actual"),
        ],
    ),
    (
        "Part B — Flowers Recognition Plots",
        [
            ("part_b_images/logreg_confusion_matrix.png", "Logistic Regression Confusion Matrix (67.23%)"),
            ("part_b_images/knn_tuning_curve.png", "Image KNN Hyperparameter Tuning Curve"),
            ("part_b_images/knn_confusion_matrix.png", "KNN Classifier Confusion Matrix (59.47%)"),
            ("part_b_images/kmeans_confusion_matrix.png", "K-Means Mapped Confusion Matrix (36.65%)"),
        ],
    ),
    (
        "Part C — SMS Spam Detection Plots",
        [
            ("part_c_text/class_distribution.png", "SMS Spam Class Distribution (Ham vs. Spam)"),
            ("part_c_text/svm_tuning_curve.png", "Linear SVM Validation Tuning Curve"),
            ("part_c_text/logreg_confusion_matrix.png", "Text Logistic Regression Confusion Matrix"),
            ("part_c_text/svm_confusion_matrix.png", "Text Linear SVM Confusion Matrix"),
        ],
    ),
]


def classify_bmi(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Overweight"
    return "Obese"


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1180px;
            padding-top: 4.25rem;
            padding-bottom: 2.5rem;
        }
        .verdict-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #2563EB;
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .verdict-spam {
            background: #FEF2F2;
            border-color: #FECACA;
            border-left: 5px solid #DC2626;
        }
        .verdict-ham {
            background: #ECFDF5;
            border-color: #A7F3D0;
            border-left: 5px solid #059669;
        }
        .verdict-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #475569;
            margin-bottom: 0.2rem;
        }
        .verdict-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
        }
        .verdict-sub {
            font-size: 0.85rem;
            color: #475569;
            margin-top: 0.25rem;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            font-size: 0.96rem;
            font-weight: 600;
            padding: 0.55rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_cached_artifact(path_str: str):
    return joblib.load(path_str)


def render_sidebar_status(status: dict[str, dict]) -> None:
    st.sidebar.subheader("Model & Pipeline Registry")
    total_count = 0
    loaded_count = 0
    for part_info in status.values():
        part_total = (
            len(part_info["preprocessors_present"])
            + len(part_info["preprocessors_missing"])
            + len(part_info["models_present"])
            + len(part_info["models_missing"])
        )
        part_loaded = len(part_info["preprocessors_present"]) + len(part_info["models_present"])
        total_count += part_total
        loaded_count += part_loaded

    ratio = float(loaded_count) / float(total_count) if total_count > 0 else 0.0
    st.sidebar.metric("Loaded Artifacts", f"{loaded_count} / {total_count}")
    st.sidebar.progress(ratio)

    for part_info in status.values():
        part_total = (
            len(part_info["preprocessors_present"])
            + len(part_info["preprocessors_missing"])
            + len(part_info["models_present"])
            + len(part_info["models_missing"])
        )
        part_loaded = len(part_info["preprocessors_present"]) + len(part_info["models_present"])
        all_ready = part_loaded == part_total
        icon = "✅" if all_ready else "⚠️"
        with st.sidebar.expander(
            f"{icon} {part_info['title']} ({part_loaded}/{part_total})",
            expanded=not all_ready,
        ):
            for prep in part_info["preprocessors_present"]:
                st.markdown(f"- ✅ `{prep}`")
            for fname in part_info["models_present"].values():
                st.markdown(f"- ✅ `{fname}`")
            for prep in part_info["preprocessors_missing"]:
                st.markdown(f"- ❌ Missing: `{prep}`")
            for fname in part_info["models_missing"].values():
                st.markdown(f"- ❌ Missing: `{fname}`")

    st.sidebar.caption(
        "Zero-Retraining Mode: pre-trained `.joblib` artifacts are cached in memory via `@st.cache_resource`."
    )


def _apply_part_a_preset(preset_key: str) -> None:
    preset = PART_A_PRESETS[preset_key]
    st.session_state["part_a_age"] = preset["age"]
    st.session_state["part_a_bmi"] = preset["bmi"]
    st.session_state["part_a_children"] = preset["children"]
    st.session_state["part_a_sex"] = preset["sex"]
    st.session_state["part_a_smoker"] = preset["smoker"]
    st.session_state["part_a_region"] = preset["region"]


def render_part_a_tab(part_status: dict) -> None:
    st.subheader("Medical Insurance Cost Prediction")
    if not part_status["ready"]:
        missing_str = ", ".join(part_status["missing_all"])
        st.warning(f"Missing artifact(s): {missing_str}")
        return

    st.session_state.setdefault("part_a_age", 30)
    st.session_state.setdefault("part_a_bmi", 25.0)
    st.session_state.setdefault("part_a_children", 0)
    st.session_state.setdefault("part_a_sex", "male")
    st.session_state.setdefault("part_a_smoker", "no")
    st.session_state.setdefault("part_a_region", "northeast")

    available_models = part_status["available_models"]
    col_left, col_right = st.columns([1.15, 1], gap="large")

    submitted = False
    selected_models = [available_models[0]]

    with col_left:
        with st.container(border=True):
            st.markdown("#### Patient Profile")
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                if st.button("🟢 Young Non-Smoker", key="preset_young", width="stretch"):
                    _apply_part_a_preset("young_non_smoker")
            with p_col2:
                if st.button("🔴 High-Risk Smoker", key="preset_smoker", width="stretch"):
                    _apply_part_a_preset("high_risk_smoker")

            if len(available_models) > 1:
                compare_mode = st.toggle(
                    "Compare all available models side-by-side",
                    value=True,
                    key="part_a_compare",
                )
            else:
                compare_mode = False

            if compare_mode:
                selected_models = list(available_models)
            else:
                chosen = st.selectbox(
                    "Select Regression Model",
                    options=available_models,
                    key="part_a_model",
                )
                selected_models = [chosen]

            with st.form("part_a_form"):
                f_col1, f_col2 = st.columns(2)
                with f_col1:
                    age = st.number_input("Age", min_value=18, max_value=100, step=1, key="part_a_age")
                    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, step=0.1, key="part_a_bmi")
                    children = st.number_input("Children", min_value=0, max_value=10, step=1, key="part_a_children")
                with f_col2:
                    sex = st.selectbox("Sex", options=["male", "female"], key="part_a_sex")
                    smoker = st.selectbox("Smoker", options=["no", "yes"], key="part_a_smoker")
                    region = st.selectbox(
                        "Region",
                        options=["northeast", "northwest", "southeast", "southwest"],
                        key="part_a_region",
                    )
                submitted = st.form_submit_button(
                    "Predict Annual Charges",
                    type="primary",
                    width="stretch",
                )

    with col_right:
        with st.container(border=True):
            st.markdown("#### Prediction Output")
            if submitted:
                results = [
                    predict_insurance(
                        age=int(age),
                        sex=sex,
                        bmi=float(bmi),
                        children=int(children),
                        smoker=smoker,
                        region=region,
                        model_name=mname,
                        models_dir=MODELS_DIR,
                        loader=load_cached_artifact,
                    )
                    for mname in selected_models
                ]
                st.session_state["part_a_last"] = {
                    "results": results,
                    "bmi": float(bmi),
                    "smoker": smoker,
                    "children": int(children),
                }

            saved_state = st.session_state.get("part_a_last")
            if not saved_state:
                st.info("Select a demo preset or adjust patient details on the left, then click **Predict Annual Charges**.")
                return

            results = saved_state["results"]
            for res in results:
                m_safe = html.escape(str(res["model_name"]))
                st.markdown(
                    f"""
                    <div class="verdict-card">
                        <div class="verdict-label">{m_safe}</div>
                        <div class="verdict-value">${res['display_charges']:,.2f} / year</div>
                        <div class="verdict-sub">Estimated annual medical insurance charges</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if res["is_negative"]:
                    st.info(
                        f"Raw {res['model_name']} output was ${res['predicted_charges']:,.2f} "
                        "(clamped to $0.00 for display)."
                    )

            if len(results) == 2:
                diff = abs(results[0]["display_charges"] - results[1]["display_charges"])
                st.metric("Model Disagreement", f"${diff:,.2f}")

            s_col1, s_col2, s_col3 = st.columns(3)
            s_col1.metric("BMI Status", classify_bmi(saved_state["bmi"]))
            s_col2.metric("Smoker", str(saved_state["smoker"]).title())
            s_col3.metric("Dependents", str(saved_state["children"]))


def render_part_b_tab(part_status: dict) -> None:
    st.subheader("Flowers Recognition (5 Classes)")
    if not part_status["ready"]:
        missing_str = ", ".join(part_status["missing_all"])
        st.warning(f"Missing artifact(s): {missing_str}")
        return

    available_models = part_status["available_models"]
    col_left, col_right = st.columns([1, 1.15], gap="large")
    pil_image = None
    classify_clicked = False
    selected_models = [available_models[0]]

    with col_left:
        with st.container(border=True):
            st.markdown("#### Upload Flower Photo")
            if len(available_models) > 1:
                compare_mode = st.toggle(
                    "Compare all image models",
                    value=False,
                    key="part_b_compare",
                )
            else:
                compare_mode = False

            if compare_mode:
                selected_models = list(available_models)
            else:
                chosen = st.selectbox(
                    "Select Image Classifier",
                    options=available_models,
                    key="part_b_model",
                )
                selected_models = [chosen]

            uploaded_file = st.file_uploader(
                "Upload a flower image",
                type=["jpg", "jpeg", "png"],
                key="part_b_uploader",
            )

            if uploaded_file is not None:
                try:
                    pil_image = Image.open(uploaded_file)
                    pil_image.load()
                except (UnidentifiedImageError, OSError):
                    st.error("Could not decode the uploaded image. Please upload a valid JPG or PNG file.")
                    pil_image = None

            if pil_image is not None:
                img_w, img_h = pil_image.size
                st.image(
                    pil_image,
                    caption=f"{img_w} x {img_h} px | Mode: {pil_image.mode} | Pipeline: 128 x 128 -> 660-D (192 global+center 1D Hellinger HSV + 144 joint 3D HSV + 324 HOG)",
                    width="stretch",
                )

            classify_clicked = st.button(
                "Classify Flower",
                type="primary",
                width="stretch",
                disabled=pil_image is None,
                key="part_b_classify",
            )

    with col_right:
        with st.container(border=True):
            st.markdown("#### Classification Result")
            if pil_image is None:
                st.info("Upload a `.jpg`, `.jpeg`, or `.png` flower photo on the left to classify it.")
                return

            if not classify_clicked:
                st.info("Image verified and ready. Click **Classify Flower** to run 660-D HSV + HOG feature extraction and predict.")
                return

            results = [
                predict_flower(
                    pil_image,
                    model_name=mname,
                    models_dir=MODELS_DIR,
                    loader=load_cached_artifact,
                )
                for mname in selected_models
            ]

            for res in results:
                cls_key = res["predicted_class"].lower()
                emoji = FLOWER_EMOJIS.get(cls_key, "🌸")
                cls_safe = html.escape(res["predicted_class"].title())
                m_safe = html.escape(str(res["model_name"]))
                conf_pct = (res["confidence"] * 100.0) if res["confidence"] is not None else 0.0
                conf_text = f"Confidence: {conf_pct:.2f}%" if res["confidence"] is not None else "Confidence: N/A"

                st.markdown(
                    f"""
                    <div class="verdict-card">
                        <div class="verdict-label">{m_safe}</div>
                        <div class="verdict-value">{emoji} {cls_safe}</div>
                        <div class="verdict-sub">{conf_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if res["probabilities"] is not None:
                    st.markdown("**Ranked Class Probability Breakdown**")
                    for cname, prob in res["probabilities"].items():
                        c_emoji = FLOWER_EMOJIS.get(cname.lower(), "🌸")
                        p_col1, p_col2 = st.columns([0.36, 0.64])
                        p_col1.markdown(f"{c_emoji} **{cname.title()}**")
                        p_col2.progress(float(prob), text=f"{prob * 100.0:.1f}%")

                    with st.expander(f"Chart & Raw Probabilities ({res['model_name']})"):
                        prob_df = pd.DataFrame(
                            {
                                "Flower Class": list(res["probabilities"].keys()),
                                "Probability": list(res["probabilities"].values()),
                            }
                        ).set_index("Flower Class")
                        st.bar_chart(prob_df, width="stretch")

                        display_df = pd.DataFrame(
                            {
                                "Flower Class": [c.title() for c in res["probabilities"].keys()],
                                "Probability (%)": [f"{p * 100.0:.2f}%" for p in res["probabilities"].values()],
                            }
                        )
                        st.dataframe(display_df, width="stretch", hide_index=True)


def render_part_c_tab(part_status: dict) -> None:
    st.subheader("SMS Spam Detection")
    if not part_status["ready"]:
        missing_str = ", ".join(part_status["missing_all"])
        st.warning(f"Missing artifact(s): {missing_str}")
        return

    st.session_state.setdefault("sms_input", "")
    available_models = part_status["available_models"]
    col_left, col_right = st.columns([1.1, 1], gap="large")
    classify_clicked = False
    selected_models = [available_models[0]]

    with col_left:
        with st.container(border=True):
            st.markdown("#### SMS Message Input")
            if len(available_models) > 1:
                compare_mode = st.toggle(
                    "Compare Logistic Regression vs. Linear SVM",
                    value=True,
                    key="part_c_compare",
                )
            else:
                compare_mode = False

            if compare_mode:
                selected_models = list(available_models)
            else:
                chosen = st.selectbox(
                    "Select Text Classifier",
                    options=available_models,
                    key="part_c_model",
                )
                selected_models = [chosen]

            b_col1, b_col2, b_col3 = st.columns(3)
            with b_col1:
                if st.button("✅ Sample Ham", key="btn_sample_ham", width="stretch"):
                    st.session_state["sms_input"] = SAMPLE_HAM_TEXT
            with b_col2:
                if st.button("🚨 Sample Spam", key="btn_sample_spam", width="stretch"):
                    st.session_state["sms_input"] = SAMPLE_SPAM_TEXT
            with b_col3:
                if st.button("Clear", key="btn_clear_sms", width="stretch"):
                    st.session_state["sms_input"] = ""

            raw_text = st.text_area(
                "Enter or paste an SMS message",
                key="sms_input",
                height=140,
                placeholder="Type an SMS message here...",
            )
            word_count = len(raw_text.split()) if raw_text.strip() else 0
            st.caption(f"{len(raw_text)} characters | {word_count} words")

            classify_clicked = st.button(
                "Classify Message",
                type="primary",
                width="stretch",
                key="part_c_classify",
            )

    with col_right:
        with st.container(border=True):
            st.markdown("#### Detection Result")
            if not classify_clicked:
                st.info("Load a sample SMS or paste your own message on the left, then click **Classify Message**.")
                return

            if not raw_text.strip():
                st.warning("Please enter an SMS message before classifying.")
                return

            results = [
                predict_sms(
                    raw_text,
                    model_name=mname,
                    models_dir=MODELS_DIR,
                    loader=load_cached_artifact,
                )
                for mname in selected_models
            ]

            for res in results:
                card_cls = "verdict-card verdict-spam" if res["is_spam"] else "verdict-card verdict-ham"
                badge_icon = "🚨" if res["is_spam"] else "✅"
                lbl_safe = html.escape(str(res["label"]))
                m_safe = html.escape(str(res["model_name"]))
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <div class="verdict-label">{m_safe}</div>
                        <div class="verdict-value">{badge_icon} {lbl_safe}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if res["confidence"] is not None:
                    st.progress(
                        float(res["confidence"]),
                        text=f"Confidence: {res['confidence'] * 100.0:.2f}%",
                    )
                elif res["decision_margin"] is not None:
                    margin = float(res["decision_margin"])
                    side_text = "Spam side (+)" if margin >= 0 else "Ham side (-)"
                    st.metric(
                        "SVM Hyperplane Margin",
                        f"{margin:+.4f}",
                        delta=side_text,
                        delta_color="off",
                    )

            cleaned_text = results[0]["cleaned_text"]
            if not cleaned_text:
                st.info(
                    "No vocabulary words remained after cleaning "
                    "(digits, punctuation, and stopwords were removed)."
                )

            with st.expander("Inspect Preprocessed Tokens"):
                st.code(cleaned_text or "(empty after stopword removal)")


def render_overview_tab() -> None:
    st.subheader("Project Overview & Verified Test Benchmarks")
    st.caption(
        "All metrics below come strictly from held-out single test evaluations (`random_state=42`, zero data leakage)."
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        with st.container(border=True):
            st.metric("Part A Winner (Insurance)", "R² = 0.8259", delta="KNN k=3 uniform | RMSE $5,451")
            st.caption("Outperforms Linear Regression (`R² 0.7774`) on non-linear smoker + BMI interactions.")
    with k2:
        with st.container(border=True):
            st.metric("Part B Winner (Flowers)", "67.23% Acc", delta="LogReg C=0.005 | Macro F1 0.6735")
            st.caption("660-D features (192 global + center-crop 1D Hellinger HSV + 144 joint 3D HSV + 324 HOG); beats KNN (`59.47%`) and K-Means (`36.65%`, Test Silh `0.0159`).")
    with k3:
        with st.container(border=True):
            st.metric("Part C Slight Edge (SMS Spam)", "0.9305 F1", delta="LinearSVC C=5.0 | 98.32% Acc")
            st.caption("Ties LogReg (`max_features=5000` cap) on accuracy (`98.32%`), with Recall `88.78%` vs. `87.76%` (`11` vs. `12` missed spam messages).")

    st.markdown("#### Complete Model Comparison Table")
    bench_df = pd.DataFrame(BENCHMARK_ROWS)
    st.dataframe(bench_df, width="stretch", hide_index=True)

    st.markdown("#### Saved Evaluation & EDA Plot Gallery")
    for group_title, plot_items in PLOT_GALLERY_GROUPS:
        existing_items = [
            (PROJECT_ROOT / rel_path, caption)
            for rel_path, caption in plot_items
            if (PROJECT_ROOT / rel_path).is_file()
        ]
        if not existing_items:
            continue
        with st.expander(f"{group_title} ({len(existing_items)} plots)"):
            for idx in range(0, len(existing_items), 2):
                cols = st.columns(2, gap="medium")
                for offset in range(2):
                    if idx + offset < len(existing_items):
                        img_path, img_caption = existing_items[idx + offset]
                        with cols[offset]:
                            st.image(str(img_path), caption=img_caption, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="ML Course Project — Multi-Modal Predictor",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    status = get_available_artifacts(models_dir=MODELS_DIR)
    render_sidebar_status(status)

    tab_a, tab_b, tab_c, tab_bench = st.tabs(
        [
            "💰 Numerical (Insurance)",
            "🌸 Images (Flowers)",
            "💬 Text (SMS Spam)",
            "📊 Project Benchmarks",
        ]
    )
    with tab_a:
        render_part_a_tab(status["part_a"])
    with tab_b:
        render_part_b_tab(status["part_b"])
    with tab_c:
        render_part_c_tab(status["part_c"])
    with tab_bench:
        render_overview_tab()


if __name__ == "__main__":
    main()
