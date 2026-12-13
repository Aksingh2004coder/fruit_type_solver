"""Train the Custom CNN using only training and validation data."""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from training.custom_cnn import build_custom_cnn
from training.data_loader import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CLASS_MAPPING,
    DEFAULT_DATASET_ROOT,
    DEFAULT_SEED,
    load_class_names,
    load_partition,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5


def create_training_callbacks(output_dir: Path) -> list[tf.keras.callbacks.Callback]:
    """Create callbacks that retain the best validation-loss checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "custom_cnn_best.keras"),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=output_dir / "custom_cnn_training_history.csv",
            append=False,
        ),
    ]


def train_custom_cnn(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    mapping_path: Path = DEFAULT_CLASS_MAPPING,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = MAX_EPOCHS,
    seed: int = DEFAULT_SEED,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """Train with raw batches; model-embedded scaling and augmentation run once.

    The test partition is deliberately not loaded or evaluated by this
    training function. Use validation data for checkpoint selection and
    evaluate the untouched test partition only after training is complete.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if max_epochs <= 0:
        raise ValueError("max_epochs must be greater than zero.")

    tf.keras.utils.set_random_seed(seed)
    class_names = load_class_names(mapping_path)
    train_dataset = load_partition(
        dataset_root / "train",
        class_names,
        training=True,
        batch_size=batch_size,
        seed=seed,
        normalization="none",
        augment=False,
    )
    validation_dataset = load_partition(
        dataset_root / "validation",
        class_names,
        training=False,
        batch_size=batch_size,
        seed=seed,
        normalization="none",
        augment=False,
    )

    model = build_custom_cnn(mapping_path, seed=seed)
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=max_epochs,
        callbacks=create_training_callbacks(output_dir),
    )
    return model, history


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the Custom CNN; use Google Colab for full training."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=DEFAULT_CLASS_MAPPING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    _, history = train_custom_cnn(
        dataset_root=args.dataset_root,
        mapping_path=args.mapping_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        seed=args.seed,
    )
    best_epoch = min(
        range(len(history.history["val_loss"])),
        key=history.history["val_loss"].__getitem__,
    ) + 1
    print(f"Completed epochs: {len(history.history['val_loss'])}")
    print(f"Best validation-loss epoch: {best_epoch}")
    print(f"Checkpoint: {args.output_dir / 'custom_cnn_best.keras'}")
    print(f"Training history: {args.output_dir / 'custom_cnn_training_history.csv'}")
    print("The test partition was not loaded or evaluated.")


if __name__ == "__main__":
    main()
