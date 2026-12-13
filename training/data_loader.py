"""Load the prepared Fruits-360 partitions as deterministic tf.data pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import tensorflow as tf

from modules.image_preprocessing import (
    IMAGE_SIZE,
    create_training_augmentation,
    normalize_for_custom_cnn,
    normalize_for_mobilenet_v2,
    preprocess_image,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "images" / "fruit_type"
DEFAULT_CLASS_MAPPING = PROJECT_ROOT / "models" / "class_mapping.json"
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42
PARTITIONS = ("train", "validation", "test")
NORMALIZATION_MODES = ("none", "custom_cnn", "mobilenet_v2")
NormalizationMode = Literal["none", "custom_cnn", "mobilenet_v2"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_class_names(mapping_path: Path = DEFAULT_CLASS_MAPPING) -> list[str]:
    """Read and validate the stable class order used by all partitions."""
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    class_names = mapping.get("class_names")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"No class_names list found in {mapping_path}")
    if not all(isinstance(name, str) and name for name in class_names):
        raise ValueError(f"Invalid class name in {mapping_path}")
    if len(set(class_names)) != len(class_names):
        raise ValueError(f"Duplicate class name in {mapping_path}")
    expected_mapping = {name: index for index, name in enumerate(class_names)}
    if mapping.get("class_to_index") != expected_mapping:
        raise ValueError(f"class_to_index does not match class_names in {mapping_path}")
    expected_index_mapping = {
        str(index): name for index, name in enumerate(class_names)
    }
    if mapping.get("index_to_class") != expected_index_mapping:
        raise ValueError(f"index_to_class does not match class_names in {mapping_path}")
    return class_names


def count_partition_images(
    partition_root: Path,
    class_names: list[str],
) -> dict[str, int]:
    """Count image files while requiring the same folders as the class mapping."""
    if not partition_root.is_dir():
        raise FileNotFoundError(f"Dataset partition not found: {partition_root}")
    actual_classes = {
        path.name for path in partition_root.iterdir() if path.is_dir()
    }
    expected_classes = set(class_names)
    if actual_classes != expected_classes:
        raise ValueError(
            f"Class folders differ in {partition_root}: "
            f"missing={sorted(expected_classes - actual_classes)}, "
            f"unexpected={sorted(actual_classes - expected_classes)}"
        )

    counts = {
        class_name: sum(
            1
            for path in (partition_root / class_name).rglob("*")
            if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
        )
        for class_name in class_names
    }
    empty_classes = [name for name, count in counts.items() if count == 0]
    if empty_classes:
        raise ValueError(f"Empty class folders in {partition_root}: {empty_classes}")
    return counts


def _normalize_batch(
    images: tf.Tensor,
    normalization: NormalizationMode,
) -> tf.Tensor:
    if normalization == "custom_cnn":
        return normalize_for_custom_cnn(images)
    if normalization == "mobilenet_v2":
        return normalize_for_mobilenet_v2(images)
    if normalization != "none":
        raise ValueError(
            f"normalization must be one of {NORMALIZATION_MODES}, got {normalization!r}"
        )
    return tf.cast(images, tf.float32)


def load_partition(
    partition_root: Path,
    class_names: list[str],
    *,
    training: bool,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    normalization: NormalizationMode = "none",
    augment: bool = False,
) -> tf.data.Dataset:
    """Create a tf.data pipeline; augmentation is explicit and training-only."""
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if normalization not in NORMALIZATION_MODES:
        raise ValueError(
            f"normalization must be one of {NORMALIZATION_MODES}, got {normalization!r}"
        )
    count_partition_images(partition_root, class_names)

    if augment and not training:
        raise ValueError("Random augmentation is allowed only for the training split.")

    dataset = tf.keras.utils.image_dataset_from_directory(
        partition_root,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        color_mode="rgb",
        batch_size=batch_size,
        image_size=IMAGE_SIZE,
        shuffle=training,
        seed=seed if training else None,
        interpolation="bilinear",
    )
    augmenter = create_training_augmentation(seed) if augment else None

    def prepare_batch(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        images = tf.cast(images, tf.float32)
        if augmenter is not None:
            images = augmenter(images, training=True)
        images = _normalize_batch(images, normalization)
        return images, labels

    dataset = dataset.map(
        prepare_batch,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options).prefetch(tf.data.AUTOTUNE)


def load_fruit_datasets(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    mapping_path: Path = DEFAULT_CLASS_MAPPING,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    normalization: NormalizationMode = "none",
    augment_training: bool = False,
) -> tuple[dict[str, tf.data.Dataset], list[str]]:
    """Load all partitions in one class order, raw and unaugmented by default.

    Set ``augment_training=True`` only when the model does not contain its own
    training augmentation layer.
    """
    class_names = load_class_names(mapping_path)
    datasets = {
        partition: load_partition(
            dataset_root / partition,
            class_names,
            training=partition == "train",
            batch_size=batch_size,
            seed=seed,
            normalization=normalization,
            augment=augment_training if partition == "train" else False,
        )
        for partition in PARTITIONS
    }
    return datasets, class_names


def save_augmentation_preview(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    mapping_path: Path = DEFAULT_CLASS_MAPPING,
    output_path: Path = PROJECT_ROOT / "results" / "augmentation_preview.png",
    *,
    seed: int = DEFAULT_SEED,
    sample_count: int = 5,
) -> Path:
    """Save originals and training-only augmented views from real training files."""
    if sample_count <= 0:
        raise ValueError("sample_count must be greater than zero.")
    class_names = load_class_names(mapping_path)
    selected_classes = class_names[: min(sample_count, len(class_names))]
    augmentation = create_training_augmentation(seed)
    samples: list[tuple[str, np.ndarray, np.ndarray]] = []

    for class_name in selected_classes:
        candidates = sorted(
            path
            for path in (dataset_root / "train" / class_name).iterdir()
            if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
        )
        if not candidates:
            raise ValueError(f"No training images found for {class_name}")
        original = preprocess_image(candidates[0])
        augmented = augmentation(
            tf.convert_to_tensor(original[None, ...], dtype=tf.float32),
            training=True,
        )[0].numpy()
        samples.append((class_name, original, augmented))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        2,
        len(samples),
        figsize=(3 * len(samples), 6),
        squeeze=False,
    )
    for column, (class_name, original, augmented) in enumerate(samples):
        axes[0, column].imshow(np.clip(original, 0, 255).astype(np.uint8))
        axes[0, column].set_title(f"Original: {class_name}")
        axes[1, column].imshow(np.clip(augmented, 0, 255).astype(np.uint8))
        axes[1, column].set_title(f"Augmented: {class_name}")
        axes[0, column].axis("off")
        axes[1, column].axis("off")

    figure.suptitle("Fruits-360 training augmentation preview")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output_path
