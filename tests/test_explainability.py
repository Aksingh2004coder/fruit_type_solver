"""Integration tests for Grad-CAM explanations using trained image models."""

from io import BytesIO
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from modules.explainability import (
    GradCAMExplainer,
    _normalize_heatmap,
)
from modules.image_classifier import FruitImageClassifier
from modules.image_preprocessing import preprocess_image
from training.data_loader import DEFAULT_DATASET_ROOT, load_class_names


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_OUTPUT_DIR = PROJECT_ROOT / "results" / "gradcam"


class GradCAMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.class_names = load_class_names()
        cls.classifier = FruitImageClassifier()
        cls.explainer = GradCAMExplainer(cls.classifier)

    def test_both_models_explain_genuine_images_from_each_class(self) -> None:
        first_image = preprocess_image(
            next(
                (DEFAULT_DATASET_ROOT / "train" / self.class_names[0]).glob("*.jpg")
            )
        )
        predictions_before = {
            model_name: self.classifier.predict_preprocessed(
                first_image,
                model_name=model_name,
            ).probabilities
            for model_name in ("custom_cnn", "mobilenet_v2")
        }

        SAMPLE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        latencies: dict[str, list[float]] = {
            "custom_cnn": [],
            "mobilenet_v2": [],
        }
        for class_name in self.class_names:
            image_path = next(
                (DEFAULT_DATASET_ROOT / "train" / class_name).glob("*.jpg")
            )
            pixels = preprocess_image(image_path)
            with Image.open(image_path) as source:
                original = np.asarray(source.convert("RGB"))

            for model_name in ("custom_cnn", "mobilenet_v2"):
                with self.subTest(class_name=class_name, model_name=model_name):
                    explanation = self.explainer.explain(
                        pixels,
                        model_name=model_name,
                        original_image=original,
                    )
                    self.assertEqual(
                        explanation.heatmap.shape,
                        original.shape[:2],
                    )
                    self.assertEqual(explanation.overlay.shape, original.shape)
                    self.assertTrue(np.isfinite(explanation.heatmap).all())
                    self.assertGreaterEqual(float(explanation.heatmap.min()), 0.0)
                    self.assertLessEqual(float(explanation.heatmap.max()), 1.0)
                    self.assertTrue(np.isfinite(explanation.confidence))
                    self.assertGreaterEqual(explanation.latency_ms, 0.0)
                    self.assertIn(
                        explanation.target_layer_name,
                        {
                            "conv2d_128",
                            "mobilenetv2_backbone/Conv_1",
                        },
                    )
                    self.assertIn(
                        explanation.activation_layer_name,
                        {"relu_128", "mobilenetv2_backbone/out_relu"},
                    )
                    latencies[model_name].append(explanation.latency_ms)
                    if class_name == self.class_names[0]:
                        if model_name == "custom_cnn":
                            Image.fromarray(original).save(
                                SAMPLE_OUTPUT_DIR
                                / f"{class_name.casefold()}_original.png"
                            )
                        Image.fromarray(explanation.colored_heatmap).save(
                            SAMPLE_OUTPUT_DIR
                            / f"{model_name}_{class_name.casefold()}_heatmap.png"
                        )
                        Image.fromarray(explanation.overlay).save(
                            SAMPLE_OUTPUT_DIR
                            / f"{model_name}_{class_name.casefold()}_overlay.png"
                        )

        for model_name, original_scores in predictions_before.items():
            predictions_after = self.classifier.predict_preprocessed(
                first_image,
                model_name=model_name,
            ).probabilities
            np.testing.assert_allclose(
                list(original_scores.values()),
                list(predictions_after.values()),
                rtol=0.0,
                atol=1e-7,
            )

        for model_name, samples in latencies.items():
            print(
                f"Grad-CAM {model_name}: mean={np.mean(samples):.2f} ms, "
                f"median={np.median(samples):.2f} ms, n={len(samples)}"
            )

    def test_grayscale_transparent_and_invalid_images(self) -> None:
        grayscale = Image.new("L", (48, 36), color=135)
        grayscale_bytes = BytesIO()
        grayscale.save(grayscale_bytes, format="PNG")

        transparent = Image.new("RGBA", (48, 36), color=(30, 150, 210, 80))
        transparent_bytes = BytesIO()
        transparent.save(transparent_bytes, format="PNG")

        for image_bytes in (grayscale_bytes.getvalue(), transparent_bytes.getvalue()):
            pixels = preprocess_image(image_bytes)
            result = self.explainer.explain(
                pixels,
                model_name="mobilenet_v2",
            )
            self.assertEqual(result.heatmap.shape, (128, 128))
            self.assertTrue(np.isfinite(result.heatmap).all())

        with self.assertRaises(ValueError):
            self.explainer.explain(
                b"not an image",
                model_name="custom_cnn",
            )

    def test_invalid_options_and_zero_gradient_heatmaps_are_safe(self) -> None:
        self.assertEqual(
            np.count_nonzero(_normalize_heatmap(np.zeros((4, 4)))),
            0,
        )
        self.assertTrue(
            np.isfinite(_normalize_heatmap(np.full((4, 4), np.nan))).all()
        )
        with self.assertRaises(ValueError):
            self.explainer.explain(
                np.zeros((128, 128, 3), dtype=np.float32),
                model_name="custom_cnn",
                class_index=10,
            )
        with self.assertRaises(ValueError):
            self.explainer.explain(
                np.zeros((128, 128, 3), dtype=np.float32),
                model_name="custom_cnn",
                overlay_opacity=1.1,
            )


if __name__ == "__main__":
    unittest.main()
