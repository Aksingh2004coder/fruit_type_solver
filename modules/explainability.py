"""Grad-CAM explanations for the trained fruit image classifiers."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import matplotlib
import numpy as np
import tensorflow as tf

from modules.image_classifier import FruitImageClassifier, ModelName
from modules.image_preprocessing import IMAGE_SIZE, ImageSource, preprocess_image


@dataclass(frozen=True)
class GradCAMResult:
    """A Grad-CAM map, visualization, and the prediction it explains."""

    model_name: ModelName
    predicted_class: str
    confidence: float
    class_index: int
    target_layer_name: str
    activation_layer_name: str
    heatmap: np.ndarray
    colored_heatmap: np.ndarray
    overlay: np.ndarray
    latency_ms: float


def _find_target_convolution(
    model: tf.keras.Model,
) -> tuple[tf.keras.Model, tf.keras.layers.Conv2D, str]:
    direct_convolutions = [
        layer
        for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if direct_convolutions:
        target = direct_convolutions[-1]
        return model, target, target.name

    nested_models = [
        layer for layer in model.layers if isinstance(layer, tf.keras.Model)
    ]
    for nested in reversed(nested_models):
        try:
            target_model, target_layer, nested_name = _find_target_convolution(
                nested
            )
        except ValueError:
            continue
        del target_model
        return nested, target_layer, f"{nested.name}/{nested_name}"

    raise ValueError(f"No Conv2D layer found in model {model.name!r}.")


def _find_cam_activation_layer(
    owner: tf.keras.Model,
    convolution: tf.keras.layers.Conv2D,
) -> tf.keras.layers.Layer:
    convolution_index = owner.layers.index(convolution)
    for layer in owner.layers[convolution_index + 1 :]:
        if isinstance(layer, tf.keras.layers.Conv2D):
            break
        if isinstance(layer, (tf.keras.layers.ReLU, tf.keras.layers.Activation)):
            return layer
    return convolution


def _normalize_heatmap(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    values = np.maximum(values, 0.0)
    maximum = float(np.max(values)) if values.size else 0.0
    if not np.isfinite(values).all() or maximum <= 0.0:
        return np.zeros(values.shape, dtype=np.float32)
    normalized = values / maximum
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)


def blend_heatmap_overlay(
    original_image: np.ndarray,
    colored_heatmap: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """Blend an RGB heatmap over an RGB source image."""
    if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be between 0 and 1.")
    original = np.asarray(original_image)
    heatmap = np.asarray(colored_heatmap)
    if (
        original.ndim != 3
        or original.shape[-1] != 3
        or heatmap.shape != original.shape
        or not np.isfinite(original).all()
        or not np.isfinite(heatmap).all()
    ):
        raise ValueError("original_image and colored_heatmap must be finite RGB arrays of equal size.")
    return np.clip(
        original.astype(np.float32) * (1.0 - opacity)
        + heatmap.astype(np.float32) * opacity,
        0.0,
        255.0,
    ).astype(np.uint8)


def _validate_pixels(pixels: np.ndarray) -> None:
    if pixels.shape != (*IMAGE_SIZE, 3):
        raise ValueError(
            f"Expected an RGB image with shape {(*IMAGE_SIZE, 3)}, "
            f"got {pixels.shape}."
        )
    if pixels.dtype != np.float32:
        raise ValueError("Preprocessed image pixels must have dtype float32.")
    if (
        not np.isfinite(pixels).all()
        or float(pixels.min()) < 0.0
        or float(pixels.max()) > 255.0
    ):
        raise ValueError("Preprocessed pixels must be finite values in the 0-255 range.")


def _call_mobile_backbone(
    model: tf.keras.Model,
    backbone: tf.keras.Model,
    backbone_index: int,
    activation_layer: tf.keras.layers.Layer,
    pixels: tf.Tensor,
) -> tuple[tf.Tensor, tf.Tensor]:
    value = pixels
    for layer in model.layers[1:backbone_index]:
        value = layer(value, training=False)

    backbone_probe = tf.keras.Model(
        backbone.inputs,
        [activation_layer.output, backbone.output],
        name=f"{backbone.name}_gradcam_probe",
    )
    activations, backbone_output = backbone_probe(value, training=False)
    value = backbone_output
    for layer in model.layers[backbone_index + 1 :]:
        value = layer(value, training=False)
    return activations, value


class GradCAMExplainer:
    """Compute explanations without changing the model or its weights."""

    def __init__(self, classifier: FruitImageClassifier | None = None) -> None:
        self.classifier = classifier or FruitImageClassifier()

    def explain(
        self,
        image: ImageSource | np.ndarray,
        *,
        model_name: ModelName,
        class_index: int | None = None,
        original_image: np.ndarray | None = None,
        overlay_opacity: float = 0.4,
    ) -> GradCAMResult:
        """Create a Grad-CAM heatmap for one model and selected class.

        ``image`` is decoded and preprocessed once when it is an image source.
        For an already-preprocessed tensor it must be raw RGB float32 pixels in
        the 0-255 range, matching the classifier inference contract.
        """
        if not math.isfinite(overlay_opacity) or not 0.0 <= overlay_opacity <= 1.0:
            raise ValueError("overlay_opacity must be between 0 and 1.")
        pixels = (
            np.asarray(image, dtype=np.float32)
            if isinstance(image, np.ndarray)
            else preprocess_image(image)
        )
        _validate_pixels(pixels)

        if original_image is None:
            original = np.clip(pixels, 0.0, 255.0).astype(np.uint8)
        else:
            original = np.asarray(original_image)
            if (
                original.ndim != 3
                or original.shape[-1] != 3
                or original.size == 0
                or not np.isfinite(original).all()
            ):
                raise ValueError("original_image must be a non-empty finite RGB array.")
            original = np.clip(original, 0, 255).astype(np.uint8)

        model = self.classifier.load_model(model_name)
        class_count = len(self.classifier.class_names)
        if class_index is not None and not 0 <= class_index < class_count:
            raise ValueError(f"class_index must be between 0 and {class_count - 1}.")

        backbone, target_layer, target_layer_name = _find_target_convolution(model)
        activation_layer = _find_cam_activation_layer(backbone, target_layer)
        activation_layer_name = (
            activation_layer.name
            if backbone is model
            else f"{backbone.name}/{activation_layer.name}"
        )
        pixels_tensor = tf.convert_to_tensor(pixels[None, ...], dtype=tf.float32)
        start = time.perf_counter()
        with tf.GradientTape() as tape:
            if backbone is model:
                grad_model = tf.keras.Model(
                    model.inputs,
                    [activation_layer.output, model.output],
                    name=f"{model.name}_gradcam_probe",
                )
                activations, predictions = grad_model(
                    pixels_tensor,
                    training=False,
                )
            else:
                backbone_index = model.layers.index(backbone)
                activations, predictions = _call_mobile_backbone(
                    model,
                    backbone,
                    backbone_index,
                    activation_layer,
                    pixels_tensor,
                )

            if predictions.shape[-1] != class_count:
                raise ValueError(
                    f"Expected {class_count} model outputs, got {predictions.shape[-1]}."
                )
            selected_index = (
                int(tf.argmax(predictions[0]).numpy())
                if class_index is None
                else class_index
            )
            class_score = predictions[:, selected_index]

        gradients = tape.gradient(class_score, activations)
        if gradients is None:
            raise ValueError(
                f"Gradients are disconnected from target layer {target_layer_name!r}."
            )
        if not bool(tf.reduce_all(tf.math.is_finite(gradients)).numpy()):
            raise ValueError("Grad-CAM gradients contain non-finite values.")

        channel_weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        raw_heatmap = tf.reduce_sum(
            channel_weights * activations,
            axis=-1,
        )[0]
        raw_heatmap = tf.nn.relu(raw_heatmap)
        raw_heatmap = tf.image.resize(
            raw_heatmap[..., tf.newaxis],
            (original.shape[0], original.shape[1]),
            method="bilinear",
        )[..., 0]
        heatmap = _normalize_heatmap(raw_heatmap.numpy())
        if not np.isfinite(heatmap).all():
            raise ValueError("Grad-CAM heatmap contains non-finite values.")
        heatmap = np.clip(heatmap, 0.0, 1.0)

        colormap = matplotlib.colormaps["jet"]
        colored_heatmap = np.asarray(colormap(heatmap)[..., :3] * 255, dtype=np.uint8)
        overlay = blend_heatmap_overlay(
            original,
            colored_heatmap,
            overlay_opacity,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        scores = predictions.numpy()[0]

        return GradCAMResult(
            model_name=model_name,
            predicted_class=self.classifier.class_names[selected_index],
            confidence=float(scores[selected_index]),
            class_index=selected_index,
            target_layer_name=target_layer_name,
            activation_layer_name=activation_layer_name,
            heatmap=heatmap,
            colored_heatmap=colored_heatmap,
            overlay=overlay,
            latency_ms=latency_ms,
        )
