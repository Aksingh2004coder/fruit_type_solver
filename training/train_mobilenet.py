"""Train MobileNetV2 in feature-extraction and fine-tuning stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import tensorflow as tf

from training.data_loader import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CLASS_MAPPING,
    DEFAULT_DATASET_ROOT,
    DEFAULT_SEED,
    load_class_names,
    load_partition,
)
from training.mobilenet_model import (
    configure_feature_extraction,
    configure_fine_tuning,
    build_mobilenet_model,
    parameter_counts,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"
MAX_FEATURE_EXTRACTION_EPOCHS = 15
MAX_FINE_TUNING_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 5


def _stage_callbacks(
    output_dir: Path,
    *,
    checkpoint_name: str,
    append_history: bool,
) -> list[tf.keras.callbacks.Callback]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            mode="min",
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / checkpoint_name),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            filename=output_dir / "mobilenet_training_history.csv",
            append=append_history,
        ),
    ]


def _minimum_history_loss(history: tf.keras.callbacks.History) -> float:
    values = history.history.get("val_loss")
    if not values:
        raise ValueError("Training history has no validation-loss values.")
    return float(min(values))


def _merge_histories(
    stage_one: tf.keras.callbacks.History,
    stage_two: tf.keras.callbacks.History,
) -> tf.keras.callbacks.History:
    merged = tf.keras.callbacks.History()
    keys = set(stage_one.history) | set(stage_two.history)
    merged.history = {
        key: list(stage_one.history.get(key, []))
        + list(stage_two.history.get(key, []))
        for key in keys
    }
    merged.epoch = list(stage_one.epoch) + list(stage_two.epoch)
    return merged


def train_mobilenet(
    dataset_root: Path = DEFAULT_DATASET_ROOT,
    mapping_path: Path = DEFAULT_CLASS_MAPPING,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    imagenet_weights: str | None = "imagenet",
) -> tuple[tf.keras.Model, tf.keras.callbacks.History, dict[str, dict[str, int]]]:
    """Train both stages using raw train/validation batches only.

    Test data is intentionally neither loaded nor used to select checkpoints.
    The final model is copied from whichever stage achieved the lower
    validation loss.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    output_dir.mkdir(parents=True, exist_ok=True)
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

    model = build_mobilenet_model(
        mapping_path,
        seed=seed,
        weights=imagenet_weights,
    )
    configure_feature_extraction(model)
    stage_parameter_counts = {"feature_extraction": parameter_counts(model)}
    stage_one = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=MAX_FEATURE_EXTRACTION_EPOCHS,
        callbacks=_stage_callbacks(
            output_dir,
            checkpoint_name="mobilenet_stage1_best.keras",
            append_history=False,
        ),
    )

    stage_one_checkpoint = output_dir / "mobilenet_stage1_best.keras"
    if not stage_one_checkpoint.is_file():
        raise FileNotFoundError(
            f"Feature-extraction checkpoint was not saved: {stage_one_checkpoint}"
        )
    stage_one_best_loss = _minimum_history_loss(stage_one)
    model = tf.keras.models.load_model(stage_one_checkpoint, compile=False)
    configure_fine_tuning(model)
    stage_parameter_counts["fine_tuning"] = parameter_counts(model)
    stage_two = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        initial_epoch=len(stage_one.epoch),
        epochs=len(stage_one.epoch) + MAX_FINE_TUNING_EPOCHS,
        callbacks=_stage_callbacks(
            output_dir,
            checkpoint_name="mobilenet_stage2_best.keras",
            append_history=True,
        ),
    )

    stage_two_checkpoint = output_dir / "mobilenet_stage2_best.keras"
    if stage_two_checkpoint.is_file() and _minimum_history_loss(stage_two) < stage_one_best_loss:
        best_checkpoint = stage_two_checkpoint
        best_stage = "fine_tuning"
    else:
        best_checkpoint = stage_one_checkpoint
        best_stage = "feature_extraction"
    final_checkpoint = output_dir / "mobilenet_best.keras"
    shutil.copy2(best_checkpoint, final_checkpoint)

    history = _merge_histories(stage_one, stage_two)
    summary = {
        "best_stage": best_stage,
        "best_validation_loss": min(
            stage_one_best_loss,
            _minimum_history_loss(stage_two),
        ),
        "completed_epochs": len(history.epoch),
        "stage_parameter_counts": stage_parameter_counts,
        "best_model": str(final_checkpoint),
        "history_csv": str(output_dir / "mobilenet_training_history.csv"),
    }
    (output_dir / "mobilenet_training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return model, history, stage_parameter_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2; use Google Colab for full training."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--mapping-path", type=Path, default=DEFAULT_CLASS_MAPPING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    _, history, stage_counts = train_mobilenet(
        dataset_root=args.dataset_root,
        mapping_path=args.mapping_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print("Completed epochs:", len(history.epoch))
    print("Stage parameter counts:", json.dumps(stage_counts, indent=2))
    print("Best checkpoint:", args.output_dir / "mobilenet_best.keras")
    print("The test partition was not loaded or evaluated.")


if __name__ == "__main__":
    main()
