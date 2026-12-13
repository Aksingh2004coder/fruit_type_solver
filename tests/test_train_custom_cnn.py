"""Tests for Custom CNN training configuration without starting training."""

from pathlib import Path
import tempfile
import unittest

import tensorflow as tf

from training.train_custom_cnn import (
    EARLY_STOPPING_PATIENCE,
    MAX_EPOCHS,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
    create_training_callbacks,
)


class CustomCNNTrainingConfigTests(unittest.TestCase):
    def test_training_limits_and_callback_settings(self) -> None:
        self.assertEqual(MAX_EPOCHS, 30)
        with tempfile.TemporaryDirectory(prefix="custom-cnn-callbacks-") as temp_dir:
            callbacks = create_training_callbacks(Path(temp_dir))

        early_stopping = next(
            callback
            for callback in callbacks
            if isinstance(callback, tf.keras.callbacks.EarlyStopping)
        )
        reduce_lr = next(
            callback
            for callback in callbacks
            if isinstance(callback, tf.keras.callbacks.ReduceLROnPlateau)
        )
        checkpoint = next(
            callback
            for callback in callbacks
            if isinstance(callback, tf.keras.callbacks.ModelCheckpoint)
        )
        csv_logger = next(
            callback
            for callback in callbacks
            if isinstance(callback, tf.keras.callbacks.CSVLogger)
        )

        self.assertEqual(early_stopping.monitor, "val_loss")
        self.assertEqual(early_stopping.patience, EARLY_STOPPING_PATIENCE)
        self.assertTrue(early_stopping.restore_best_weights)
        self.assertEqual(reduce_lr.monitor, "val_loss")
        self.assertEqual(reduce_lr.factor, REDUCE_LR_FACTOR)
        self.assertEqual(reduce_lr.patience, REDUCE_LR_PATIENCE)
        self.assertTrue(checkpoint.save_best_only)
        self.assertEqual(checkpoint.monitor, "val_loss")
        self.assertEqual(Path(checkpoint.filepath).name, "custom_cnn_best.keras")
        self.assertEqual(
            checkpoint.filepath.format(epoch=1, val_loss=0.5),
            str(Path(temp_dir) / "custom_cnn_best.keras"),
        )
        self.assertFalse(csv_logger.append)
        self.assertEqual(
            Path(csv_logger.filename).name,
            "custom_cnn_training_history.csv",
        )


if __name__ == "__main__":
    unittest.main()
