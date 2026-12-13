"""Build and configure the FruitSort MobileNetV2 transfer-learning model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from modules.image_preprocessing import IMAGE_SIZE, create_training_augmentation
from training.data_loader import DEFAULT_CLASS_MAPPING, DEFAULT_SEED, load_class_names


INPUT_SHAPE = (*IMAGE_SIZE, 3)
NUM_FINE_TUNE_LAYERS = 30
BACKBONE_NAME = "mobilenetv2_backbone"
AUGMENTATION_LAYER_NAME = "fruit_training_augmentation"
PREPROCESSING_LAYER_NAME = "mobilenet_v2_preprocessing"


def build_mobilenet_model(
    mapping_path: Path = DEFAULT_CLASS_MAPPING,
    *,
    seed: int = DEFAULT_SEED,
    weights: str | None = "imagenet",
) -> tf.keras.Model:
    """Create a MobileNetV2 classifier that accepts raw 0-255 RGB pixels.

    The embedded Rescaling layer implements the official MobileNetV2
    ``preprocess_input`` transform (x / 127.5 - 1) and is serialization-safe.
    Augmentation is embedded and automatically disabled for inference.
    """
    class_names = load_class_names(mapping_path)
    if not class_names:
        raise ValueError(f"No classes found in {mapping_path}")
    tf.keras.utils.set_random_seed(seed)

    inputs = tf.keras.Input(shape=INPUT_SHAPE, dtype=tf.float32, name="fruit_image")
    x = create_training_augmentation(seed)(inputs)
    x = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1.0,
        name=PREPROCESSING_LAYER_NAME,
    )(x)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights=weights,
        name=BACKBONE_NAME,
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dense(128, name="dense_128")(x)
    x = tf.keras.layers.ReLU(name="dense_relu")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout_0_3")(x)
    outputs = tf.keras.layers.Dense(
        len(class_names),
        activation="softmax",
        name="class_probabilities",
    )(x)

    model = tf.keras.Model(inputs, outputs, name="fruit_type_mobilenet_v2")
    compile_mobilenet_model(model, learning_rate=0.001)
    return model


def compile_mobilenet_model(
    model: tf.keras.Model,
    *,
    learning_rate: float,
) -> None:
    """Compile the classifier with Adam and sparse categorical accuracy."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


def configure_feature_extraction(model: tf.keras.Model) -> None:
    """Freeze all backbone layers for stage-one feature extraction."""
    backbone = model.get_layer(BACKBONE_NAME)
    backbone.trainable = False
    compile_mobilenet_model(model, learning_rate=0.001)


def configure_fine_tuning(
    model: tf.keras.Model,
    *,
    unfreeze_last_layers: int = NUM_FINE_TUNE_LAYERS,
    learning_rate: float = 0.00001,
) -> None:
    """Unfreeze the requested final backbone layers, keeping BatchNorm frozen."""
    if unfreeze_last_layers <= 0:
        raise ValueError("unfreeze_last_layers must be greater than zero.")
    backbone = model.get_layer(BACKBONE_NAME)
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = False
    for layer in backbone.layers[-unfreeze_last_layers:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    compile_mobilenet_model(model, learning_rate=learning_rate)


def parameter_counts(model: tf.keras.Model) -> dict[str, int]:
    """Return total and trainable parameter counts for the current stage."""
    trainable = sum(int(np.prod(variable.shape)) for variable in model.trainable_weights)
    non_trainable = sum(
        int(np.prod(variable.shape)) for variable in model.non_trainable_weights
    )
    return {
        "total": model.count_params(),
        "trainable": trainable,
        "non_trainable": non_trainable,
    }


def preprocessing_matches_official(
    raw_pixels: np.ndarray | tf.Tensor,
) -> bool:
    """Check that the embedded transform agrees with MobileNetV2 preprocess_input."""
    raw_tensor = tf.cast(tf.convert_to_tensor(raw_pixels), tf.float32)
    expected = tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.identity(raw_tensor)
    )
    actual = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5,
        offset=-1.0,
    )(raw_tensor)
    return bool(
        tf.reduce_all(tf.abs(actual - expected) <= 1e-6).numpy()
    )
