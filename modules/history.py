"""SQLite persistence and filtering for fruit prediction history."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Iterable, Iterator

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "prediction_history.sqlite3"


@contextmanager
def _connect(
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> Iterator[sqlite3.Connection]:
    database_path = Path(database_path)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_history(database_path: Path = DEFAULT_DATABASE_PATH) -> None:
    """Create the local history table if it does not exist."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                model_name TEXT NOT NULL,
                input_type TEXT NOT NULL CHECK (
                    input_type IN ('numerical', 'image', 'batch_image')
                ),
                predicted_fruit TEXT NOT NULL,
                confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
                input_digest TEXT,
                idempotency_key TEXT NOT NULL UNIQUE
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_prediction_history_created "
            "ON prediction_history(created_at)"
        )


def record_prediction(
    *,
    model_name: str,
    input_type: str,
    predicted_fruit: str,
    confidence: float,
    idempotency_key: str,
    input_digest: str | None = None,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> bool:
    """Store one prediction; return False when its event was already recorded."""
    if input_type not in {"numerical", "image", "batch_image"}:
        raise ValueError(f"Unsupported prediction input_type: {input_type!r}")
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    if not model_name.strip() or not predicted_fruit.strip():
        raise ValueError("model_name and predicted_fruit must not be empty.")
    if not idempotency_key.strip():
        raise ValueError("idempotency_key must not be empty.")

    initialize_history(database_path)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _connect(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT OR IGNORE INTO prediction_history (
                created_at, model_name, input_type, predicted_fruit,
                confidence, input_digest, idempotency_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                model_name,
                input_type,
                predicted_fruit,
                confidence,
                input_digest,
                idempotency_key,
            ),
        )
        return cursor.rowcount == 1


def get_history(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    model_names: Iterable[str] | None = None,
    fruit_names: Iterable[str] | None = None,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> pd.DataFrame:
    """Return records filtered by UTC date, model, and predicted fruit."""
    initialize_history(database_path)
    clauses: list[str] = []
    parameters: list[object] = []
    if start_date:
        clauses.append("date(created_at) >= date(?)")
        parameters.append(start_date)
    if end_date:
        clauses.append("date(created_at) <= date(?)")
        parameters.append(end_date)

    for column, values in (
        ("model_name", model_names),
        ("predicted_fruit", fruit_names),
    ):
        selected = sorted(set(values or []))
        if selected:
            placeholders = ",".join("?" for _ in selected)
            clauses.append(f"{column} IN ({placeholders})")
            parameters.extend(selected)

    query = (
        "SELECT id, created_at, model_name, input_type, predicted_fruit, "
        "confidence, input_digest FROM prediction_history"
    )
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC, id DESC"
    with _connect(database_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


def list_filter_values(
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> tuple[list[str], list[str]]:
    """Return the models and predicted fruit labels currently in history."""
    initialize_history(database_path)
    with _connect(database_path) as connection:
        models = connection.execute(
            "SELECT DISTINCT model_name FROM prediction_history ORDER BY model_name"
        ).fetchall()
        fruits = connection.execute(
            "SELECT DISTINCT predicted_fruit FROM prediction_history "
            "ORDER BY predicted_fruit"
        ).fetchall()
    return (
        [row["model_name"] for row in models],
        [row["predicted_fruit"] for row in fruits],
    )


def clear_history(database_path: Path = DEFAULT_DATABASE_PATH) -> int:
    """Delete all prediction records and return the number removed."""
    initialize_history(database_path)
    with _connect(database_path) as connection:
        cursor = connection.execute("DELETE FROM prediction_history")
        return cursor.rowcount
