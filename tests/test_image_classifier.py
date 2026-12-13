"""Integration tests for trained fruit image classifiers."""

from io import BytesIO
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from modules.image_classifier import FruitImageClassifier
from modules.image_preprocessing import preprocess_image
from training.data_loader import DEFAULT_DATASET_ROOT, load_class_names


class FruitImageClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.class_names = load_class_names()
        cls.sample_path = next(
            path
            for path in sorted(
                (DEFAULT_DATASET_ROOT / "train" / cls.class_names[0]).iterdir()
            )
            if path.suffix.casefold() in {".jpg", ".jpeg", ".png"}
        )
        cls.classifier = FruitImageClassifier()

    def test_predict_returns_all_probabilities_top_three_and_latency(self) -> None:
        for model_name in ("custom_cnn", "mobilenet_v2"):
            result = self.classifier.predict(
                self.sample_path,
                model_name=model_name,
            )
            self.assertEqual(len(result.probabilities), 10)
            self.assertEqual(list(result.probabilities), self.class_names)
            self.assertEqual(len(result.top_three), 3)
            self.assertEqual(result.top_three[0]["class_name"], result.predicted_class)
            self.assertGreaterEqual(result.inference_latency_ms, 0)
            self.assertAlmostEqual(sum(result.probabilities.values()), 1.0, places=5)
            self.assertEqual(
                [item["probability"] for item in result.top_three],
                sorted(
                    (item["probability"] for item in result.top_three),
                    reverse=True,
                ),
            )

    def test_compare_runs_both_models_and_reports_agreement(self) -> None:
        result = self.classifier.compare(self.sample_path)
        self.assertIn("agreement", result)
        predictions = result["predictions"]
        self.assertEqual(set(predictions), {"custom_cnn", "mobilenet_v2"})
        self.assertEqual(
            predictions["custom_cnn"]["model_name"],
            "custom_cnn",
        )
        self.assertEqual(
            predictions["mobilenet_v2"]["model_name"],
            "mobilenet_v2",
        )
        self.assertIsInstance(result["agreement"], bool)

    def test_default_model_matches_comparison_recommendation(self) -> None:
        result = self.classifier.predict(self.sample_path)
        self.assertEqual(result.model_name, "mobilenet_v2")

    def test_threshold_validation_and_missing_model_errors(self) -> None:
        with self.assertRaises(ValueError):
            FruitImageClassifier(low_confidence_threshold=1.1)

        with tempfile.TemporaryDirectory(prefix="missing-fruit-model-") as temp_dir:
            classifier = FruitImageClassifier(
                model_paths={
                    "custom_cnn": Path(temp_dir) / "missing.keras",
                }
            )
            with self.assertRaises(FileNotFoundError):
                classifier.load_model("custom_cnn")

    def test_low_confidence_warning_is_triggered_below_threshold(self) -> None:
        result = self.classifier.predict(
            self.sample_path,
            model_name="custom_cnn",
            low_confidence_threshold=1.0,
        )
        if result.confidence >= 1.0:
            self.skipTest("This sample saturates the model's softmax output at 1.0.")
        self.assertTrue(result.low_confidence)
        self.assertIsNotNone(result.warning)
        self.assertIn("not calibrated", result.warning)

    def test_all_ten_genuine_categories_work_in_both_models(self) -> None:
        for class_name in self.class_names:
            with self.subTest(class_name=class_name):
                sample = next(
                    path
                    for path in sorted(
                        (DEFAULT_DATASET_ROOT / "train" / class_name).iterdir()
                    )
                    if path.suffix.casefold() in {".jpg", ".jpeg", ".png"}
                )
                result = self.classifier.compare(sample)
                self.assertEqual(
                    set(result["predictions"]),
                    {"custom_cnn", "mobilenet_v2"},
                )
                for prediction in result["predictions"].values():
                    self.assertEqual(
                        list(prediction["probabilities"]),
                        self.class_names,
                    )
                    self.assertAlmostEqual(
                        sum(prediction["probabilities"].values()),
                        1.0,
                        places=5,
                    )

    def test_grayscale_transparent_and_invalid_images(self) -> None:
        gray = Image.new("L", (32, 24), color=128)
        gray_bytes = BytesIO()
        gray.save(gray_bytes, format="PNG")
        gray_pixels = preprocess_image(gray_bytes.getvalue())
        self.assertEqual(gray_pixels.shape, (128, 128, 3))
        self.assertEqual(gray_pixels.dtype.name, "float32")

        rgba = Image.new("RGBA", (32, 24), color=(20, 120, 200, 80))
        rgba_bytes = BytesIO()
        rgba.save(rgba_bytes, format="PNG")
        rgba_pixels = preprocess_image(rgba_bytes.getvalue())
        self.assertEqual(rgba_pixels.shape, (128, 128, 3))
        self.assertTrue((rgba_pixels >= 0).all())
        self.assertTrue((rgba_pixels <= 255).all())

        with self.assertRaises(ValueError):
            preprocess_image(b"not an image")

    def test_repeated_predictions_reuse_loaded_model_and_scores(self) -> None:
        model = self.classifier.load_model("mobilenet_v2")
        first = self.classifier.predict(
            self.sample_path,
            model_name="mobilenet_v2",
        )
        second = self.classifier.predict(
            self.sample_path,
            model_name="mobilenet_v2",
        )
        self.assertIs(model, self.classifier.load_model("mobilenet_v2"))
        self.assertEqual(first.predicted_class, second.predicted_class)
        self.assertEqual(first.probabilities, second.probabilities)


if __name__ == "__main__":
    unittest.main()
