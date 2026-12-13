"""Validate, decode, resize, and normalize uploaded fruit images."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError


IMAGE_SIZE = (128, 128)
SUPPORTED_IMAGE_FORMATS = frozenset({"JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF"})
MAX_IMAGE_PIXELS = 40_000_000
ImageSource = (
    str
    | Path
    | bytes
    | bytearray
    | memoryview
    | BinaryIO
    | Image.Image
)


def _read_source_bytes(source: object) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)

    getvalue = getattr(source, "getvalue", None)
    if callable(getvalue):
        image_bytes = getvalue()
    else:
        read = getattr(source, "read", None)
        if not callable(read):
            raise ValueError(
                "Image input must be a path, bytes, PIL image, or binary file."
            )
        tell = getattr(source, "tell", None)
        seek = getattr(source, "seek", None)
        position = None
        if callable(tell):
            try:
                position = tell()
            except (OSError, ValueError):
                position = None
        if callable(seek):
            seek(0)
        try:
            image_bytes = read()
        finally:
            if position is not None and callable(seek):
                seek(position)

    if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        raise ValueError("Image input did not provide binary data.")
    return bytes(image_bytes)


def _validate_open_image(image: Image.Image) -> Image.Image:
    if image.format is not None and image.format not in SUPPORTED_IMAGE_FORMATS:
        raise ValueError(f"Unsupported image format: {image.format}")
    if image.width <= 0 or image.height <= 0:
        raise ValueError("Image dimensions must be positive.")
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image exceeds the maximum supported size of {MAX_IMAGE_PIXELS:,} pixels."
        )
    image.load()
    return image.copy()


def _decode_image(
    source: ImageSource,
) -> tuple[Image.Image, bytes | None, str | None]:
    if isinstance(source, Image.Image):
        image_format = source.format
        return _validate_open_image(source), None, image_format

    try:
        image_bytes = (
            Path(source).read_bytes()
            if isinstance(source, (str, Path))
            else _read_source_bytes(source)
        )
        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format
            return _validate_open_image(image), image_bytes, image_format
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("Unable to read or decode the uploaded image.") from error


def _convert_to_rgb(image: Image.Image) -> Image.Image:
    if "A" in image.getbands() or "transparency" in image.info:
        rgba_image = image.convert("RGBA")
        white_background = Image.new("RGBA", rgba_image.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_background, rgba_image).convert("RGB")
    return image.convert("RGB")


def preprocess_image(
    source: ImageSource,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Return one validated RGB image as float32 pixels in the 0-255 range."""
    if len(image_size) != 2 or any(dimension <= 0 for dimension in image_size):
        raise ValueError("image_size must contain two positive dimensions.")

    image, encoded_bytes, image_format = _decode_image(source)
    rgb_image = _convert_to_rgb(image)
    if encoded_bytes is not None and image_format == "JPEG":
        try:
            decoded = tf.io.decode_jpeg(encoded_bytes, channels=3)
        except tf.errors.InvalidArgumentError as error:
            raise ValueError("Unable to decode the uploaded JPEG image.") from error
    else:
        decoded = tf.convert_to_tensor(np.asarray(rgb_image), dtype=tf.uint8)
    pixels = tf.image.resize(
        decoded,
        image_size,
        method="bilinear",
    ).numpy()
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.shape != (image_size[0], image_size[1], 3):
        raise ValueError(f"Unexpected preprocessed image shape: {pixels.shape}")
    return pixels


def normalize_for_custom_cnn(images: np.ndarray | tf.Tensor) -> tf.Tensor:
    """Scale raw 0-255 pixel values to float32 in the 0-1 range."""
    return tf.cast(tf.convert_to_tensor(images), tf.float32) / 255.0


def normalize_for_mobilenet_v2(images: np.ndarray | tf.Tensor) -> tf.Tensor:
    """Apply MobileNetV2's official preprocessing to raw 0-255 pixels."""
    raw_pixels = tf.cast(tf.convert_to_tensor(images), tf.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(raw_pixels)


def create_training_augmentation(seed: int = 42) -> tf.keras.Sequential:
    """Build the seeded augmentation pipeline for training images only."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.1, seed=seed + 1),
            tf.keras.layers.RandomZoom(0.1, seed=seed + 2),
            tf.keras.layers.RandomTranslation(0.1, 0.1, seed=seed + 3),
            tf.keras.layers.RandomContrast(0.1, seed=seed + 4),
        ],
        name="fruit_training_augmentation",
    )
