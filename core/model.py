
"""ResNet50 model for diabetic retinopathy grading (ICDR 0-4)."""

import os
import numpy as np
from PIL import Image

IMG_SIZE = 224

LABELS = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "resnet50_improved.keras"
)


def load_model(path=MODEL_PATH):
    """Load the trained ResNet50 model."""
    if not os.path.exists(path):
        return None

    import tensorflow as tf
    return tf.keras.models.load_model(path)


def preprocess(image):
    """Convert PIL image into a model-ready array."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))

    return np.expand_dims(
        np.asarray(img, dtype=np.float32),
        axis=0
    )



def predict(model, image):
    """Predict diabetic retinopathy grade."""

    input_data = preprocess(image)

    # Direct model inference to reduce prediction overhead
    probs = np.asarray(
        model(input_data, training=False)
    )[0]

    idx = int(np.argmax(probs))

    return {
        "grade": idx,
        "label": LABELS[idx],
        "confidence": float(probs[idx]),
        "probabilities": {
            LABELS[i]: float(probs[i])
            for i in range(len(LABELS))
        }
    }
