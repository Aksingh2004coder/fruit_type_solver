"""Tests for MobileNetV2 training-stage callback configuration."""

from pathlib import Path
import tempfile
import unittest

import tensorflow as tf

from training.train_mobilenet import (
    EARLY_STOPPING_PATIENCE,
    MAX_FEATURE_EXTRACTION_EPOCHS,
    MAX_FINE_TUNING_EPOCHS,
    _stage_callbacks,
)


class MobileNetTrainingConfigTests(unittest.TestCase):
    def test_stage_epochs_and_validation_callbacks(self) -> None:
        self.assertEqual(MAX_FEATURE_EXTRACTION_EPOCHS, 15)
        self.assertEqual(MAX_FINE_TUNING_EPOCHS, 15)
        with tempfile.TemporaryDirectory(prefix="mobilenet-callbacks-") as temp_dir:
            callbacks = _stage_callbacks(
                Path(temp_dir),
                checkpoint_name="stage.keras",
                append_history=False,
            )

        early_stopping = next(
            item
            for item in callbacks
            if isinstance(item, tf.keras.callbacks.EarlyStopping)
        )
        checkpoint = next(
            item
            for item in callbacks
            if isinstance(item, tf.keras.callbacks.ModelCheckpoint)
        )
        logger = next(
            item for item in callbacks if isinstance(item, tf.keras.callbacks.CSVLogger)
        )
        self.assertEqual(early_stopping.monitor, "val_loss")
        self.assertEqual(early_stopping.patience, EARLY_STOPPING_PATIENCE)
        self.assertTrue(early_stopping.restore_best_weights)
        self.assertEqual(checkpoint.monitor, "val_loss")
        self.assertTrue(checkpoint.save_best_only)
        self.assertTrue(checkpoint.filepath.endswith("stage.keras"))
        self.assertFalse(logger.append)


if __name__ == "__main__":
    unittest.main()
