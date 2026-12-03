
import time
import streamlit as st
from PIL import Image

from core.model import LABELS, load_model, predict

CONFIDENCE_THRESHOLD = 0.60
MAX_IMAGE_SIZE = 1600

st.set_page_config(
    page_title="RetinoAI Sahayak",
    layout="centered"
)

st.title("RetinoAI Sahayak")
st.caption("AI-based diabetic retinopathy grading prototype.")

st.warning(
    "Research prototype only. Not a medical device. "
    "A qualified doctor must review every result."
)


@st.cache_resource
def get_model():
    return load_model()


model = get_model()

if model is None:
    st.error("Trained model not found. Check your model path.")

uploaded = st.file_uploader(
    "Upload a retinal fundus image",
    type=["png", "jpg", "jpeg"]
)

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        image.load()

    except Exception:
        st.error("Unable to read this image. Please upload a valid PNG or JPG.")

    else:
        st.image(image, caption="Uploaded retinal image", use_container_width=True)

        if st.button(
            "Predict DR Level",
            type="primary",
            disabled=model is None
        ):
            with st.spinner("Analysing retinal image..."):
                start_time = time.perf_counter()
                result = predict(model, image)
                elapsed_time = time.perf_counter() - start_time

            st.caption(f"Prediction time: {elapsed_time:.2f} seconds")
            st.subheader("Prediction Result")

            predicted_grade = result["grade"]
            predicted_label = result["label"]
            confidence = result["confidence"]

            if predicted_grade == 0:
                st.info("Top predicted category: No DR")
            else:
                st.warning(f"Top predicted category: {predicted_label}")

            st.write(f"Model confidence: {confidence:.1%}")

            if confidence < CONFIDENCE_THRESHOLD:
                st.warning(
                    "Low confidence: This is an uncertain experimental prediction. "
                    "Please consult an ophthalmologist."
                )

            st.markdown("### Probability by grade")

            for label in LABELS:
                p = result["probabilities"][label]
                st.write(f"{label}: {p:.1%}")
                st.progress(p)