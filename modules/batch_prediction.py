"""Batch inference for uploaded fruit images."""

from __future__ import annotations

import hashlib
import time
from typing import Iterable

import pandas as pd

from modules.image_classifier import FruitImageClassifier, ModelName


def _uploaded_file_parts(uploaded_file: object) -> tuple[str, bytes]:
    name = getattr(uploaded_file, "name", None)
    if name is not None and callable(getattr(uploaded_file, "getvalue", None)):
        return str(name), bytes(uploaded_file.getvalue())
    if isinstance(uploaded_file, tuple) and len(uploaded_file) == 2:
        return str(uploaded_file[0]), bytes(uploaded_file[1])
    raise ValueError("Each batch item must be an uploaded file or (filename, bytes).")


def classify_batch(
    uploaded_files: Iterable[object],
    *,
    model_name: ModelName,
    classifier: FruitImageClassifier | None = None,
) -> dict[str, object]:
    """Classify each upload independently and retain per-file validation errors."""
    if model_name not in {"custom_cnn", "mobilenet_v2"}:
        raise ValueError("Batch classification requires Custom CNN or MobileNetV2.")

    image_classifier = classifier or FruitImageClassifier()
    image_classifier.load_model(model_name)
    rows: list[dict[str, object]] = []
    category_counts: dict[str, int] = {}
    batch_start = time.perf_counter()

    for uploaded_file in uploaded_files:
        try:
            filename, image_bytes = _uploaded_file_parts(uploaded_file)
        except (TypeError, ValueError) as error:
            rows.append(
                {
                    "filename": str(getattr(uploaded_file, "name", "unknown")),
                    "predicted_fruit": None,
                    "confidence": None,
                    "inference_time_ms": None,
                    "status": "error",
                    "error": str(error),
                    "input_digest": None,
                    "model_name": model_name,
                }
            )
            continue

        digest = hashlib.sha256(image_bytes).hexdigest()
        try:
            prediction = image_classifier.predict(
                image_bytes,
                model_name=model_name,
            )
        except (ValueError, OSError) as error:
            rows.append(
                {
                    "filename": filename,
                    "predicted_fruit": None,
                    "confidence": None,
                    "inference_time_ms": None,
                    "status": "error",
                    "error": str(error),
                    "input_digest": digest,
                    "model_name": model_name,
                }
            )
            continue

        category_counts[prediction.predicted_class] = (
            category_counts.get(prediction.predicted_class, 0) + 1
        )
        rows.append(
            {
                "filename": filename,
                "predicted_fruit": prediction.predicted_class,
                "confidence": prediction.confidence,
                "inference_time_ms": prediction.inference_latency_ms,
                "status": "success",
                "error": None,
                "input_digest": digest,
                "model_name": model_name,
            }
        )

    processing_time = time.perf_counter() - batch_start
    return {
        "model_name": model_name,
        "results": pd.DataFrame(rows),
        "category_distribution": category_counts,
        "processing_time_seconds": processing_time,
        "total_images": len(rows),
        "successful_images": sum(row["status"] == "success" for row in rows),
        "failed_images": sum(row["status"] == "error" for row in rows),
    }


def batch_results_csv(results: pd.DataFrame) -> bytes:
    """Serialize batch results for a CSV download."""
    columns = [
        "filename",
        "predicted_fruit",
        "confidence",
        "inference_time_ms",
        "status",
        "error",
        "model_name",
    ]
    return results.reindex(columns=columns).to_csv(index=False).encode("utf-8")
