
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50, DenseNet121, EfficientNetB0
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess


def build_model(model_name, num_classes=5, input_shape=(224, 224, 3)):

    inputs = layers.Input(shape=input_shape)

    if model_name == "ResNet50":
        x = resnet_preprocess(inputs)
        base_model = ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )

    elif model_name == "DenseNet121":
        x = densenet_preprocess(inputs)
        base_model = DenseNet121(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )

    elif model_name == "EfficientNetB0":
        x = inputs
        base_model = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )

    else:
        raise ValueError("Invalid model name")

    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
