"""Build and smoke-test the FruitSort AI 2.0 custom convolutional network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import tensorflow as tf

from training.data_loader import (
    DEFAULT_CLASS_MAPPING,
    DEFAULT_DATASET_ROOT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    load_class_names,
    load_partition,
)
from modules.image_preprocessing import IMAGE_SIZE, create_training_augmentation


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
INPUT_SHAPE = (*IMAGE_SIZE, 3)
INITIAL_LEARNING_RATE = 0.001
AUGMENTATION_LAYER_NAME = "fruit_training_augmentation"


def build_custom_cnn(
    mapping_path: Path = DEFAULT_CLASS_MAPPING,
    *,
    seed: int = DEFAULT_SEED,
    include_augmentation: bool = True,
) -> tf.keras.Model:
    """Build and compile the CNN using the exact class-mapping order.

    The model accepts float32 RGB pixels in the original 0-255 range. When
    ``include_augmentation`` is enabled, augmentation runs only when the model
    is called with ``training=True``. Do not also normalize or augment these
    batches in the input pipeline.
    """
    class_names = load_class_names(mapping_path)
    tf.keras.utils.set_random_seed(seed)

    inputs = tf.keras.Input(shape=INPUT_SHAPE, dtype=tf.float32, name="fruit_image")
    x = inputs
    if include_augmentation:
        x = create_training_augmentation(seed)(x)

    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="custom_cnn_rescaling")(x)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(
            filters,
            kernel_size=(3, 3),
            padding="same",
            name=f"conv2d_{filters}",
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"batch_norm_{filters}")(x)
        x = tf.keras.layers.ReLU(name=f"relu_{filters}")(x)
        x = tf.keras.layers.MaxPooling2D(
            pool_size=(2, 2),
            name=f"max_pool_{filters}",
        )(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dense(128, name="dense_128")(x)
    x = tf.keras.layers.ReLU(name="dense_relu")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout_0_3")(x)
    outputs = tf.keras.layers.Dense(
        len(class_names),
        activation="softmax",
        name="class_probabilities",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="fruit_type_custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=INITIAL_LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def parameter_counts(model: tf.keras.Model) -> dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts."""
    trainable = sum(int(np.prod(variable.shape)) for variable in model.trainable_weights)
    non_trainable = sum(
        int(np.prod(variable.shape)) for variable in model.non_trainable_weights
    )
    return {
        "total": model.count_params(),
        "trainable": trainable,
        "non_trainable": non_trainable,
    }


def save_architecture_artifacts(
    model: tf.keras.Model,
    class_names: list[str],
    output_dir: Path = DEFAULT_RESULTS_DIR,
    *,
    seed: int = DEFAULT_SEED,
) -> tuple[Path, Path]:
    """Save a readable architecture configuration and generated model summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = parameter_counts(model)
    has_augmentation = any(
        layer.name == AUGMENTATION_LAYER_NAME for layer in model.layers
    )
    model_json = json.loads(model.to_json())
    config = {
        "model_name": model.name,
        "input_shape": list(INPUT_SHAPE),
        "class_names": class_names,
        "class_to_index": {
            class_name: index for index, class_name in enumerate(class_names)
        },
        "preprocessing": {
            "input_pixel_range": [0, 255],
            "color_mode": "RGB",
            "resize": [128, 128],
            "normalization": "Rescaling(1/255) inside the model",
            "augmentation_inside_model": has_augmentation,
            "augmentation_training_only": has_augmentation,
        },
        "layers": [
            {"name": "fruit_image", "type": "Input", "shape": list(INPUT_SHAPE)},
            {
                "name": AUGMENTATION_LAYER_NAME,
                "type": "RandomFlip, RandomRotation, RandomZoom, "
                "RandomTranslation, RandomContrast",
                "included": has_augmentation,
            },
            {"name": "custom_cnn_rescaling", "type": "Rescaling", "scale": 1 / 255},
            *[
                {
                    "name": f"conv2d_{filters}",
                    "type": "Conv2D",
                    "filters": filters,
                    "kernel_size": [3, 3],
                    "padding": "same",
                    "following_layers": [
                        f"batch_norm_{filters}",
                        f"relu_{filters}",
                        f"max_pool_{filters}",
                    ],
                }
                for filters in (32, 64, 128)
            ],
        ],
        "head": [
            {"type": "GlobalAveragePooling2D"},
            {"type": "Dense", "units": 128},
            {"type": "ReLU"},
            {"type": "Dropout", "rate": 0.3},
            {"type": "Dense", "units": len(class_names), "activation": "softmax"},
        ],
        "compile": {
            "optimizer": "Adam",
            "initial_learning_rate": INITIAL_LEARNING_RATE,
            "loss": "SparseCategoricalCrossentropy",
            "metric": "SparseCategoricalAccuracy",
        },
        "random_seed": seed,
        "parameters": counts,
        "keras_model_json": model_json,
    }
    config_path = output_dir / "custom_cnn_architecture.json"
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    summary_lines: list[str] = []
    model.summary(print_fn=summary_lines.append)
    summary_lines.extend(
        [
            "",
            "Parameter counts:",
            f"Total: {counts['total']:,}",
            f"Trainable: {counts['trainable']:,}",
            f"Non-trainable: {counts['non_trainable']:,}",
        ]
    )
    summary_path = output_dir / "custom_cnn_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    return config_path, summary_path


def run_forward_smoke_test(
    model: tf.keras.Model,
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    mapping_path: Path = DEFAULT_CLASS_MAPPING,
) -> dict[str, object]:
    """Run inference, training-mode augmentation, and serialization on real images."""
    class_names = load_class_names(mapping_path)
    training_dataset = load_partition(
        dataset_root / "train",
        class_names,
        training=True,
        batch_size=DEFAULT_BATCH_SIZE,
        seed=DEFAULT_SEED,
        normalization="none",
        augment=False,
    )
    images, _ = next(iter(training_dataset))
    expected_batch_shape = (DEFAULT_BATCH_SIZE, *INPUT_SHAPE)
    if tuple(images.shape) != expected_batch_shape:
        raise AssertionError(
            f"Expected raw image batch {expected_batch_shape}, got {tuple(images.shape)}"
        )
    if float(tf.reduce_min(images)) < 0 or float(tf.reduce_max(images)) > 255:
        raise AssertionError("The model input batch must remain in the 0-255 range.")

    inference_output = model(images, training=False)
    expected_output_shape = (DEFAULT_BATCH_SIZE, len(class_names))
    if tuple(inference_output.shape) != expected_output_shape:
        raise AssertionError(
            f"Expected model output {expected_output_shape}, "
            f"got {tuple(inference_output.shape)}"
        )
    probability_sums = tf.reduce_sum(inference_output, axis=1)
    if not bool(
        tf.reduce_all(tf.abs(probability_sums - 1.0) <= 1e-5).numpy()
    ):
        raise AssertionError("Softmax outputs do not sum to one per image.")

    with tempfile.TemporaryDirectory(prefix="fruit-sort-cnn-") as temp_dir:
        model_path = Path(temp_dir) / "custom_cnn.keras"
        model.save(model_path)
        restored_model = tf.keras.models.load_model(model_path, compile=False)
        restored_output = restored_model(images, training=False)
        max_restore_difference = float(
            tf.reduce_max(tf.abs(inference_output - restored_output)).numpy()
        )
        if max_restore_difference > 1e-6:
            raise AssertionError(
                f"Model save/load changed inference output by "
                f"{max_restore_difference}"
            )

    training_output = model(images, training=True)
    if tuple(training_output.shape) != expected_output_shape:
        raise AssertionError(
            f"Expected training-mode output {expected_output_shape}, "
            f"got {tuple(training_output.shape)}"
        )

    return {
        "input_shape": tuple(images.shape),
        "input_range": (
            float(tf.reduce_min(images).numpy()),
            float(tf.reduce_max(images).numpy()),
        ),
        "output_shape": tuple(inference_output.shape),
        "probability_sum_range": (
            float(tf.reduce_min(probability_sums).numpy()),
            float(tf.reduce_max(probability_sums).numpy()),
        ),
        "save_load_max_difference": max_restore_difference,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and smoke-test the untrained Fruits-360 custom CNN."
    )
    parser.add_argument("--mapping-path", type=Path, default=DEFAULT_CLASS_MAPPING)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    class_names = load_class_names(args.mapping_path)
    model = build_custom_cnn(args.mapping_path, seed=DEFAULT_SEED)
    model.summary()
    config_path, summary_path = save_architecture_artifacts(
        model,
        class_names,
        args.output_dir,
        seed=DEFAULT_SEED,
    )
    counts = parameter_counts(model)
    print("\nParameter counts:")
    print(f"Total: {counts['total']:,}")
    print(f"Trainable: {counts['trainable']:,}")
    print(f"Non-trainable: {counts['non_trainable']:,}")

    smoke_result = run_forward_smoke_test(
        model,
        dataset_root=args.dataset_root,
        mapping_path=args.mapping_path,
    )
    print("\nGenuine-image forward-pass smoke test (untrained model):")
    print(f"Input batch shape: {smoke_result['input_shape']}")
    print(f"Input pixel range: {smoke_result['input_range']}")
    print(f"Output shape: {smoke_result['output_shape']}")
    print(f"Softmax sum range: {smoke_result['probability_sum_range']}")
    print(
        "Save/load maximum output difference: "
        f"{smoke_result['save_load_max_difference']:.8f}"
    )
    print(f"Architecture configuration: {config_path}")
    print(f"Model summary: {summary_path}")
    print("No model training was performed; output values are not fruit predictions.")


if __name__ == "__main__":
    main()
