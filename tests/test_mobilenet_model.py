"""Architecture, preprocessing, and fine-tuning tests for MobileNetV2."""

import unittest
from pathlib import Path
import tempfile

import numpy as np
import tensorflow as tf

from training.data_loader import DEFAULT_CLASS_MAPPING, load_class_names
from training.mobilenet_model import (
    AUGMENTATION_LAYER_NAME,
    BACKBONE_NAME,
    PREPROCESSING_LAYER_NAME,
    build_mobilenet_model,
    configure_feature_extraction,
    configure_fine_tuning,
    parameter_counts,
    preprocessing_matches_official,
)


class MobileNetModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.class_names = load_class_names(DEFAULT_CLASS_MAPPING)
        cls.model = build_mobilenet_model(
            DEFAULT_CLASS_MAPPING,
            seed=42,
            weights=None,
        )

    def test_architecture_mapping_and_raw_input_shape(self) -> None:
        self.assertEqual(self.model.input_shape, (None, 128, 128, 3))
        self.assertEqual(self.model.output_shape, (None, 10))
        self.assertEqual(
            self.model.get_layer("class_probabilities").units,
            len(self.class_names),
        )
        self.assertIsInstance(
            self.model.get_layer(AUGMENTATION_LAYER_NAME),
            tf.keras.Sequential,
        )
        self.assertIsInstance(
            self.model.get_layer(PREPROCESSING_LAYER_NAME),
            tf.keras.layers.Rescaling,
        )
        backbone = self.model.get_layer(BACKBONE_NAME)
        self.assertFalse(backbone.trainable)
        self.assertFalse(backbone.get_layer("Conv1").trainable)
        self.assertEqual(len(backbone.output_shape), 4)

    def test_embedded_preprocessing_matches_official_transform_once(self) -> None:
        pixels = tf.reshape(tf.range(5 * 128 * 128 * 3, dtype=tf.float32), (5, 128, 128, 3))
        pixels = tf.math.floormod(pixels, 256.0)
        self.assertTrue(preprocessing_matches_official(pixels))
        preprocessing_layers = [
            layer
            for layer in self.model.layers
            if layer.name == PREPROCESSING_LAYER_NAME
        ]
        self.assertEqual(len(preprocessing_layers), 1)

    def test_fine_tuning_unfreezes_only_last_layers_and_keeps_batch_norm_frozen(self) -> None:
        configure_feature_extraction(self.model)
        feature_counts = parameter_counts(self.model)
        self.assertLess(feature_counts["trainable"], feature_counts["total"])
        configure_fine_tuning(self.model)
        backbone = self.model.get_layer(BACKBONE_NAME)
        trainable_backbone_layers = [
            layer for layer in backbone.layers if layer.trainable
        ]
        self.assertGreater(len(trainable_backbone_layers), 0)
        self.assertLessEqual(len(trainable_backbone_layers), 30)
        self.assertTrue(
            all(
                not layer.trainable
                for layer in backbone.layers
                if isinstance(layer, tf.keras.layers.BatchNormalization)
            )
        )
        fine_tune_counts = parameter_counts(self.model)
        self.assertGreater(fine_tune_counts["trainable"], feature_counts["trainable"])
        self.assertAlmostEqual(
            float(self.model.optimizer.learning_rate.numpy()),
            0.00001,
            places=8,
        )
        configure_feature_extraction(self.model)

    def test_forward_pass_outputs_class_probabilities(self) -> None:
        raw_images = tf.random.uniform(
            (2, 128, 128, 3),
            minval=0,
            maxval=256,
            dtype=tf.float32,
            seed=42,
        )
        output = self.model(raw_images, training=False)
        self.assertEqual(tuple(output.shape), (2, len(self.class_names)))
        np.testing.assert_allclose(
            tf.reduce_sum(output, axis=1).numpy(),
            np.ones(2),
            atol=1e-5,
        )

    def test_model_round_trips_through_keras_format(self) -> None:
        raw_images = tf.random.uniform(
            (1, 128, 128, 3),
            minval=0,
            maxval=256,
            dtype=tf.float32,
            seed=21,
        )
        expected = self.model(raw_images, training=False).numpy()
        with tempfile.TemporaryDirectory(prefix="mobilenet-model-test-") as temp_dir:
            model_path = Path(temp_dir) / "mobilenet.keras"
            self.model.save(model_path)
            restored = tf.keras.models.load_model(model_path, compile=False)
            configure_fine_tuning(restored)
            self.assertGreater(
                parameter_counts(restored)["trainable"],
                parameter_counts(self.model)["trainable"],
            )
            actual = restored(raw_images, training=False).numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
