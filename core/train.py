
import os
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from .cnn_models import build_model
from .model import IMG_SIZE

NUM_CLASSES = 5


def train_model(model_name, data_dir, epochs=10, fine_tune_epochs=5):

    print(f"\nPreparing {model_name}...")

    common = dict(
        validation_split=0.2,
        seed=42,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=8,
        label_mode="categorical"
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, subset="training", **common
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, subset="validation", **common
    )

    if train_ds.class_names != [str(i) for i in range(5)]:
        raise ValueError("Expected class folders 0, 1, 2, 3, 4")

    labels = []
    for _, y in train_ds:
        labels.extend(tf.argmax(y, axis=1).numpy())

    weights = compute_class_weight(
        class_weight="balanced",
        classes=__import__("numpy").array(range(NUM_CLASSES)),
        y=labels
    )

    class_weights = {i: float(weights[i]) for i in range(NUM_CLASSES)}

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1)
    ])

    train_ds = train_ds.map(
        lambda x, y: (augmentation(x, training=True), y)
    )

    model = build_model(model_name)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )
    ]

    # Stage 1: Train classification layers
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )

    # Stage 2: Fine-tune the final CNN layers
    base = next(
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
    )

    base.trainable = True

    for layer in base.layers[:-30]:
        layer.trainable = False

    # Keep Batch Normalization layers frozen
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_tune_epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )

    os.makedirs("models", exist_ok=True)

    save_path = os.path.join(
        "models", model_name.lower() + "_improved.keras"
    )

    model.save(save_path)

    print(f"Saved improved model: {save_path}")

    return model
