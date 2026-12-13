"""Tests for the custom CNN architecture and Keras serialization."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from training.custom_cnn import (
    AUGMENTATION_LAYER_NAME,
    INPUT_SHAPE,
    build_custom_cnn,
    parameter_counts,
    save_architecture_artifacts,
)
from training.data_loader import (
    DEFAULT_CLASS_MAPPING,
    DEFAULT_DATASET_ROOT,
    load_class_names,
    load_partition,
)


class CustomCNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.class_names = load_class_names(DEFAULT_CLASS_MAPPING)
        cls.model = build_custom_cnn(DEFAULT_CLASS_MAPPING, seed=42)

    def test_architecture_matches_mapping_and_compile_configuration(self) -> None:
        self.assertEqual(self.model.input_shape, (None, *INPUT_SHAPE))
        self.assertEqual(self.model.output_shape, (None, len(self.class_names)))
        self.assertEqual(self.model.get_layer("class_probabilities").units, 10)
        self.assertEqual(self.model.get_layer("conv2d_32").filters, 32)
        self.assertEqual(self.model.get_layer("conv2d_64").filters, 64)
        self.assertEqual(self.model.get_layer("conv2d_128").filters, 128)
        self.assertIsInstance(
            self.model.get_layer(AUGMENTATION_LAYER_NAME),
            tf.keras.Sequential,
        )
        self.assertIsInstance(
            self.model.get_layer("custom_cnn_rescaling"),
            tf.keras.layers.Rescaling,
        )
        self.assertIsInstance(
            self.model.loss,
            tf.keras.losses.SparseCategoricalCrossentropy,
        )
        self.assertIsInstance(self.model.optimizer, tf.keras.optimizers.Adam)
        self.assertAlmostEqual(
            float(self.model.optimizer.learning_rate.numpy()),
            0.001,
        )
        self.assertEqual(
            self.model.get_layer("class_probabilities").units,
            len(self.class_names),
        )
        compile_config = self.model.get_compile_config()
        self.assertEqual(
            compile_config["metrics"][0]["config"]["name"],
            "accuracy",
        )

    def test_real_image_forward_pass_and_save_load_round_trip(self) -> None:
        train_root = DEFAULT_DATASET_ROOT / "train"
        if not train_root.is_dir():
            self.skipTest("Prepared Fruits-360 training images are not available.")

        dataset = load_partition(
            train_root,
            self.class_names,
            training=True,
            batch_size=32,
            seed=42,
            normalization="none",
            augment=False,
        )
        images, _ = next(iter(dataset))
        self.assertEqual(tuple(images.shape), (32, *INPUT_SHAPE))
        self.assertGreater(float(tf.reduce_max(images)), 1.0)

        outputs = self.model(images, training=False)
        self.assertEqual(tuple(outputs.shape), (32, len(self.class_names)))
        np.testing.assert_allclose(
            tf.reduce_sum(outputs, axis=1).numpy(),
            np.ones(32),
            atol=1e-5,
        )

        with tempfile.TemporaryDirectory(prefix="custom-cnn-test-") as temp_dir:
            saved_model = Path(temp_dir) / "custom_cnn.keras"
            self.model.save(saved_model)
            restored_model = tf.keras.models.load_model(saved_model, compile=False)
            restored_outputs = restored_model(images, training=False)
            np.testing.assert_allclose(
                outputs.numpy(),
                restored_outputs.numpy(),
                atol=1e-6,
            )

    def test_training_augmentation_is_embedded_and_validation_rejects_it(self) -> None:
        train_root = DEFAULT_DATASET_ROOT / "train"
        if not train_root.is_dir():
            self.skipTest("Prepared Fruits-360 training images are not available.")

        dataset = load_partition(
            train_root,
            self.class_names,
            training=True,
            batch_size=1,
            seed=42,
            normalization="none",
            augment=False,
        )
        images, _ = next(iter(dataset))
        augmenter = self.model.get_layer(AUGMENTATION_LAYER_NAME)
        unchanged = augmenter(images, training=False)
        augmented = augmenter(images, training=True)
        np.testing.assert_array_equal(unchanged.numpy(), images.numpy())
        self.assertEqual(tuple(augmented.shape), tuple(images.shape))
        self.assertFalse(np.array_equal(augmented.numpy(), images.numpy()))

        with self.assertRaises(ValueError):
            load_partition(
                DEFAULT_DATASET_ROOT / "validation",
                self.class_names,
                training=False,
                augment=True,
            )

    def test_architecture_and_summary_artifacts_are_written(self) -> None:
        with tempfile.TemporaryDirectory(prefix="custom-cnn-artifacts-") as temp_dir:
            config_path, summary_path = save_architecture_artifacts(
                self.model,
                self.class_names,
                Path(temp_dir),
            )
            self.assertTrue(config_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertIn("conv2d_128", summary_path.read_text(encoding="utf-8"))
            counts = parameter_counts(self.model)
            self.assertEqual(
                counts["total"],
                counts["trainable"] + counts["non_trainable"],
            )


if __name__ == "__main__":
    unittest.main()
