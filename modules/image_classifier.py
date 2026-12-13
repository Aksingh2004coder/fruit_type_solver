"""Inference helpers for the trained fruit-type image classifiers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Literal

import numpy as np
import tensorflow as tf

from modules.image_preprocessing import IMAGE_SIZE, ImageSource, preprocess_image
from training.data_loader import DEFAULT_CLASS_MAPPING, load_class_names


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATHS = {
    "custom_cnn": PROJECT_ROOT / "models" / "custom_cnn_best.keras",
    "mobilenet_v2": PROJECT_ROOT / "models" / "mobilenet_best.keras",
}
ModelName = Literal["custom_cnn", "mobilenet_v2"]
DEFAULT_MODEL_NAME: ModelName = "mobilenet_v2"
MODEL_NORMALIZATION = {
    "custom_cnn": (1.0 / 255.0, 0.0),
    "mobilenet_v2": (1.0 / 127.5, -1.0),
}


@dataclass(frozen=True)
class PredictionResult:
    """One model's class scores and timing for an image."""

    model_name: ModelName
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    top_three: list[dict[str, float | str]]
    inference_latency_ms: float
    low_confidence: bool
    warning: str | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""
        return asdict(self)


def _rescaling_layers(model: tf.keras.Model) -> list[tf.keras.layers.Rescaling]:
    found: list[tf.keras.layers.Rescaling] = []
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Rescaling):
            found.append(layer)
        if isinstance(layer, tf.keras.Model) and layer is not model:
            found.extend(_rescaling_layers(layer))
    return found


class FruitImageClassifier:
    """Load and use the trained Custom CNN and MobileNetV2 classifiers.

    Uploaded images are decoded to raw float32 RGB pixels in the 0-255 range.
    Each loaded model must contain exactly one matching Rescaling layer, so
    model-specific normalization cannot accidentally be applied twice.
    Softmax scores are model outputs, not calibrated probabilities or
    guarantees that a prediction is correct.
    """

    def __init__(
        self,
        *,
        mapping_path: Path = DEFAULT_CLASS_MAPPING,
        model_paths: dict[ModelName, Path] | None = None,
        low_confidence_threshold: float = 0.60,
    ) -> None:
        self.class_names = load_class_names(mapping_path)
        self.low_confidence_threshold = self._validate_threshold(
            low_confidence_threshold
        )
        self.model_paths = {
            **DEFAULT_MODEL_PATHS,
            **(model_paths or {}),
        }
        self._models: dict[ModelName, tf.keras.Model] = {}

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("low_confidence_threshold must be between 0 and 1.")
        return float(threshold)

    def load_model(self, model_name: ModelName) -> tf.keras.Model:
        """Load and validate one trained classifier, caching it in memory."""
        if model_name not in DEFAULT_MODEL_PATHS:
            raise ValueError(
                f"model_name must be one of {tuple(DEFAULT_MODEL_PATHS)}, "
                f"got {model_name!r}"
            )
        if model_name in self._models:
            return self._models[model_name]

        model_path = Path(self.model_paths[model_name])
        if not model_path.is_file():
            raise FileNotFoundError(f"Trained model not found: {model_path}")
        model = tf.keras.models.load_model(
            model_path,
            compile=False,
            safe_mode=True,
        )
        if tuple(model.input_shape[1:]) != (*IMAGE_SIZE, 3):
            raise ValueError(
                f"{model_name} expects {model.input_shape}, "
                f"not (None, {IMAGE_SIZE[0]}, {IMAGE_SIZE[1]}, 3)."
            )
        if model.output_shape[-1] != len(self.class_names):
            raise ValueError(
                f"{model_name} outputs {model.output_shape[-1]} classes, "
                f"but the mapping contains {len(self.class_names)}."
            )

        layers = _rescaling_layers(model)
        if len(layers) != 1:
            raise ValueError(
                f"{model_name} must contain exactly one embedded Rescaling layer; "
                f"found {len(layers)}."
            )
        expected_scale, expected_offset = MODEL_NORMALIZATION[model_name]
        if not math.isclose(float(layers[0].scale), expected_scale, rel_tol=1e-6) or not math.isclose(
            float(layers[0].offset),
            expected_offset,
            abs_tol=1e-6,
        ):
            raise ValueError(
                f"{model_name} has an unexpected embedded normalization layer: "
                f"scale={layers[0].scale}, offset={layers[0].offset}."
            )
        self._models[model_name] = model
        return model

    def _predict_pixels(
        self,
        pixels: np.ndarray,
        model_name: ModelName,
        threshold: float,
        *,
        device: str | None = None,
    ) -> PredictionResult:
        if pixels.shape != (*IMAGE_SIZE, 3):
            raise ValueError(
                f"Expected an RGB image with shape {(*IMAGE_SIZE, 3)}, "
                f"got {pixels.shape}."
            )
        if pixels.dtype != np.float32:
            raise ValueError("Preprocessed image pixels must have dtype float32.")
        if not np.isfinite(pixels).all() or float(pixels.min()) < 0 or float(pixels.max()) > 255:
            raise ValueError("Preprocessed pixels must be finite values in the 0-255 range.")

        model = self.load_model(model_name)
        batch = tf.convert_to_tensor(pixels[None, ...], dtype=tf.float32)
        start = time.perf_counter()
        if device is None:
            output = model(batch, training=False)
        else:
            with tf.device(device):
                output = model(batch, training=False)
        scores = output.numpy()[0]
        latency_ms = (time.perf_counter() - start) * 1000.0
        if scores.shape != (len(self.class_names),):
            raise ValueError(
                f"Unexpected output shape from {model_name}: {scores.shape}"
            )
        if not np.isfinite(scores).all() or not np.isclose(
            float(scores.sum()),
            1.0,
            atol=1e-5,
        ):
            raise ValueError(f"{model_name} returned invalid class probabilities.")

        top_indices = np.argsort(-scores, kind="stable")[:3]
        probabilities = {
            class_name: float(scores[index])
            for index, class_name in enumerate(self.class_names)
        }
        top_three = [
            {
                "class_name": self.class_names[int(index)],
                "probability": float(scores[index]),
            }
            for index in top_indices
        ]
        top_index = int(top_indices[0])
        confidence = float(scores[top_index])
        low_confidence = confidence < threshold
        warning = None
        if low_confidence:
            warning = (
                f"Top softmax score {confidence:.3f} is below the configured "
                f"threshold {threshold:.3f}. Scores are not calibrated and do "
                "not guarantee correctness."
            )
        return PredictionResult(
            model_name=model_name,
            predicted_class=self.class_names[top_index],
            confidence=confidence,
            probabilities=probabilities,
            top_three=top_three,
            inference_latency_ms=latency_ms,
            low_confidence=low_confidence,
            warning=warning,
        )

    def predict(
        self,
        image: ImageSource,
        *,
        model_name: ModelName = DEFAULT_MODEL_NAME,
        low_confidence_threshold: float | None = None,
    ) -> PredictionResult:
        """Predict one uploaded image and return all scores plus its top three."""
        threshold = self._validate_threshold(
            self.low_confidence_threshold
            if low_confidence_threshold is None
            else low_confidence_threshold
        )
        pixels = preprocess_image(image)
        return self.predict_preprocessed(
            pixels,
            model_name=model_name,
            low_confidence_threshold=threshold,
        )

    def predict_preprocessed(
        self,
        pixels: np.ndarray,
        *,
        model_name: ModelName = DEFAULT_MODEL_NAME,
        low_confidence_threshold: float | None = None,
    ) -> PredictionResult:
        """Predict from validated raw RGB pixels returned by ``preprocess_image``."""
        threshold = self._validate_threshold(
            self.low_confidence_threshold
            if low_confidence_threshold is None
            else low_confidence_threshold
        )
        return self._predict_pixels(pixels, model_name, threshold)

    def compare(
        self,
        image: ImageSource,
        *,
        low_confidence_threshold: float | None = None,
    ) -> dict[str, object]:
        """Run both classifiers on the same once-preprocessed image."""
        threshold = self._validate_threshold(
            self.low_confidence_threshold
            if low_confidence_threshold is None
            else low_confidence_threshold
        )
        pixels = preprocess_image(image)
        return self.compare_preprocessed(
            pixels,
            low_confidence_threshold=threshold,
        )

    def compare_preprocessed(
        self,
        pixels: np.ndarray,
        *,
        low_confidence_threshold: float | None = None,
    ) -> dict[str, object]:
        """Compare both models using one already-preprocessed raw RGB image."""
        threshold = self._validate_threshold(
            self.low_confidence_threshold
            if low_confidence_threshold is None
            else low_confidence_threshold
        )
        custom = self._predict_pixels(pixels, "custom_cnn", threshold)
        mobilenet = self._predict_pixels(pixels, "mobilenet_v2", threshold)
        return {
            "predictions": {
                "custom_cnn": custom.to_dict(),
                "mobilenet_v2": mobilenet.to_dict(),
            },
            "agreement": custom.predicted_class == mobilenet.predicted_class,
        }

    def benchmark(
        self,
        image: ImageSource,
        *,
        model_name: ModelName,
        warmup_runs: int = 5,
        repetitions: int = 30,
        device: str = "/CPU:0",
    ) -> dict[str, float | int | str | list[float]]:
        """Measure model-only latency after warm-ups on one preprocessed image."""
        if warmup_runs < 0:
            raise ValueError("warmup_runs cannot be negative.")
        if repetitions <= 0:
            raise ValueError("repetitions must be greater than zero.")
        pixels = preprocess_image(image)
        model = self.load_model(model_name)
        batch = tf.convert_to_tensor(pixels[None, ...], dtype=tf.float32)

        for _ in range(warmup_runs):
            with tf.device(device):
                model(batch, training=False).numpy()

        measurements: list[float] = []
        for _ in range(repetitions):
            start = time.perf_counter()
            with tf.device(device):
                model(batch, training=False).numpy()
            measurements.append((time.perf_counter() - start) * 1000.0)
        values = np.asarray(measurements, dtype=np.float64)
        return {
            "model_name": model_name,
            "device": device,
            "warmup_runs": warmup_runs,
            "repetitions": repetitions,
            "mean_ms": float(np.mean(values)),
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "measurements_ms": values.tolist(),
        }
