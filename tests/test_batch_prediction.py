"""Focused tests for resilient batch classification."""

from types import SimpleNamespace
import unittest

from modules.batch_prediction import batch_results_csv, classify_batch


class StubClassifier:
    def load_model(self, model_name: str) -> object:
        return object()

    def predict(self, image_bytes: bytes, *, model_name: str):
        if image_bytes.startswith(b"invalid"):
            raise ValueError("Unable to read or decode the uploaded image.")
        return SimpleNamespace(
            predicted_class="Apple",
            confidence=0.93,
            inference_latency_ms=12.5,
        )


class BatchPredictionTests(unittest.TestCase):
    def test_invalid_upload_does_not_interrupt_valid_predictions(self) -> None:
        result = classify_batch(
            [
                ("good.jpg", b"valid image bytes"),
                ("bad.jpg", b"invalid image bytes"),
            ],
            model_name="custom_cnn",
            classifier=StubClassifier(),
        )

        self.assertEqual(result["total_images"], 2)
        self.assertEqual(result["successful_images"], 1)
        self.assertEqual(result["failed_images"], 1)
        self.assertEqual(result["category_distribution"], {"Apple": 1})
        self.assertEqual(result["results"].iloc[0]["predicted_fruit"], "Apple")
        self.assertEqual(result["results"].iloc[1]["status"], "error")
        self.assertIn(b"filename,predicted_fruit", batch_results_csv(result["results"]))

    def test_batch_model_selection_is_limited_to_image_models(self) -> None:
        with self.assertRaises(ValueError):
            classify_batch([], model_name="compare")


if __name__ == "__main__":
    unittest.main()
