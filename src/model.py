# src/model.py
# Builds a MobileNetV2 transfer-learning classifier for 7 PCB classes.

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def build_mobilenet_classifier(
    num_classes: int = 7,
    img_size: int = 224,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """
    Create a MobileNetV2 transfer-learning model with a frozen base
    and a new classification head on top.
    """
    base_model = MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze pretrained base first so we only train the new top head in Day 4
    base_model.trainable = False

    inputs = layers.Input(shape=(img_size, img_size, 3), name="image_input")
    x = layers.Lambda(preprocess_input, name="mobilenet_preprocess")(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.2, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="circuitcheck_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model