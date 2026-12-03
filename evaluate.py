
import os
import argparse
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score
)

IMG_SIZE = 224

LABELS = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


def evaluate_model(model_name):

    model_path = os.path.join("models", model_name + ".keras")

    print("\n" + "=" * 50)
    print("Evaluating:", model_name.upper())
    print("=" * 50)

    model = tf.keras.models.load_model(model_path)

    test_ds = tf.keras.utils.image_dataset_from_directory(
        "data/test",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=8,
        shuffle=False,
        label_mode="categorical"
    )

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)

        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))

    print("\nAccuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(
        y_true, y_pred, average="macro", zero_division=0
    ))
    print("Recall:", recall_score(
        y_true, y_pred, average="macro", zero_division=0
    ))
    print("F1 Score:", f1_score(
        y_true, y_pred, average="macro", zero_division=0
    ))
    print("Quadratic Weighted Kappa:", cohen_kappa_score(
        y_true, y_pred, weights="quadratic"
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
        target_names=LABELS,
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4]))

    del model
    tf.keras.backend.clear_session()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    evaluate_model(args.model)
