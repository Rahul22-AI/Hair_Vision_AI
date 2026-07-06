"""
Stage.py
---------
NEW PAGE added to Hair_Tracker_AI: detects Norwood hair-loss stage (1-7)
from an uploaded photo. The original repo had disease classification and
hair-type classification, but nothing that estimates *severity/stage* of
hair loss from an image — this page fills that gap.

Written in the same style as the existing Disease.py page (same
file-uploader pattern, same styling approach) so it feels like a native
part of the app rather than a bolted-on module.

Runs in DEMO MODE with a clearly labeled mock prediction if
hair_stage_cnn_model.h5 hasn't been trained/placed yet (see
AI_Models/Stage_Classification/train_stage_model.py) — this lets you test
and present the full page before training finishes.
"""

import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os
from gradcam_utils import make_gradcam_heatmap, overlay_heatmap

STAGE_MODEL_PATH = "Hair_Tracker_AI/StreamlitApp/hair_stage_cnn_model.h5"
IMG_SIZE = (150, 150)  # consistent with this repo's existing disease/type models

STAGE_CAUSES = {
    1: ["Minimal/no visible hair loss — genetics still the primary long-term factor to watch."],
    2: ["Early hairline recession — often genetic (androgenetic alopecia); may also reflect normal aging."],
    3: ["Noticeable temple recession — genetic factors are the most common driver at this stage."],
    4: ["Crown thinning becomes visible alongside recession — genetic + hormonal (DHT sensitivity) factors."],
    5: ["Frontal and crown areas are more connected — genetic pattern baldness progressing; consult a dermatologist."],
    6: ["Advanced pattern loss — strongly associated with genetic predisposition; treatment options should be discussed with a specialist."],
    7: ["Most advanced Norwood stage — genetic factors dominant; surgical options (e.g. transplant) are typically the main path forward, discuss with a specialist."],
}

STAGE_RECOMMENDATIONS = {
    "early": [  # stages 1-2
        "Preventive care (gentle handling, balanced diet) is most effective now.",
        "Early consultation with a dermatologist can help monitor progression.",
    ],
    "moderate": [  # stages 3-5
        "Consult a dermatologist about clinically studied options such as topical minoxidil.",
        "Avoid unproven 'miracle' hair growth products marketed online.",
    ],
    "advanced": [  # stages 6-7
        "A dermatologist or hair-restoration specialist can discuss medical and surgical options.",
        "Emotional wellbeing matters too — advanced hair loss is common and manageable with the right support.",
    ],
}

DISCLAIMER = (
    "This estimate is based on visual pattern recognition only and is not a "
    "medical diagnosis. Please consult a licensed dermatologist for an "
    "accurate assessment."
)


@st.cache_resource
def load_stage_model():
    if not os.path.exists(STAGE_MODEL_PATH):
        return None
    return tf.keras.models.load_model(STAGE_MODEL_PATH)


def preprocess_image(img):
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)


def get_recommendation_bucket(stage):
    if stage <= 2:
        return "early"
    elif stage <= 5:
        return "moderate"
    return "advanced"


def run_page():
    st.markdown(
        '<div class="image-uploader"><h3>Upload a photo of your hairline/scalp to estimate hair-loss stage (Norwood 1-7)</h3></div>',
        unsafe_allow_html=True,
    )

    model = load_stage_model()
    demo_mode = model is None
    if demo_mode:
        st.warning(
            "⚠️ DEMO MODE — hair_stage_cnn_model.h5 not found in StreamlitApp/. "
            "Showing a fixed mock prediction so you can test this page's flow. "
            "Train the model first (see AI_Models/Stage_Classification/train_stage_model.py)."
        )

    uploaded_file = st.file_uploader(
        label="Choose a jpg/jpeg file", type=("jpg", "jpeg"), key="file-upload-stage",
        help="Upload a clear front-facing photo of your hairline/scalp",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image.resize((300, 300)), caption="Uploaded Image", width=300)

        processed_image = preprocess_image(image)

        if demo_mode:
            stage = 4
            confidence = 0.71
        else:
            prediction = model.predict(processed_image, verbose=0)
            stage = int(np.argmax(prediction, axis=1)[0]) + 1  # folders are named "1".."7"
            confidence = float(np.max(prediction))

        st.markdown(
            f'<div class="prediction-box">Predicted Norwood Stage: {stage} / 7 '
            f'({confidence*100:.1f}% confidence)</div>',
            unsafe_allow_html=True,
        )

        # --- Grad-CAM explainability -------------------------------------
        if not demo_mode:
            st.markdown("#### Where the model looked (Grad-CAM)")
            try:
                heatmap, _ = make_gradcam_heatmap(processed_image, model, input_shape=IMG_SIZE + (3,))
                original_resized = np.array(image.resize(IMG_SIZE))
                overlay = overlay_heatmap(original_resized, heatmap)
                st.image(overlay, caption="Highlighted regions influenced this prediction most", width=300)
            except Exception as e:
                st.info(f"Grad-CAM visualization unavailable: {e}")

        st.markdown("#### Possible Contributing Factors")
        for cause in STAGE_CAUSES.get(stage, []):
            st.markdown(f"- {cause}")

        st.markdown("#### General Recommendations")
        bucket = get_recommendation_bucket(stage)
        for rec in STAGE_RECOMMENDATIONS[bucket]:
            st.markdown(f"- {rec}")

        st.info(DISCLAIMER)
