# src/model.py
# Builds and fine-tunes a MobileNetV2 classifier for 7 PCB classes with
# training-only data augmentation inside the model graph.

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


def build_mobilenet_classifier(
    num_classes: int = 7,
    img_size: int = 224,
    learning_rate: float = 1e-3,
    dropout_rate: float = 0.2,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """
    Create a MobileNetV2 transfer-learning model with training-only augmentation
    and a frozen base for Stage 1 head training. Returns (model, base_model).
    """
    aug = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.05),
        ],
        name="train_augmentation",
    )

    base_model = MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    # Stage 1: freeze pretrained base so only the classification head trains first
    base_model.trainable = False

    inputs = layers.Input(shape=(img_size, img_size, 3), name="image_input")
    # Keras RandomFlip/RandomRotation run only when training=True
    x = aug(inputs)
    # MobileNetV2 expects pixel values scaled to [-1, 1]
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="mobilenet_rescale")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="circuitcheck_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_top_layers(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    unfreeze_last_n: int = 30,
    learning_rate: float = 1e-5,
) -> tf.keras.Model:
    """
    Stage 2 fine-tuning: enable training on `base_model`, keep all layers except
    the last `unfreeze_last_n` frozen, and recompile with a low learning rate.
    """
    base_model.trainable = True
    cutoff = max(0, len(base_model.layers) - unfreeze_last_n)
    for idx, layer in enumerate(base_model.layers):
        layer.trainable = idx >= cutoff

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model