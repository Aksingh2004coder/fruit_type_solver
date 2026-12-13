"""SQLite history filtering and idempotency tests."""

from pathlib import Path
import tempfile
import unittest

from modules.history import (
    clear_history,
    get_history,
    list_filter_values,
    record_prediction,
)


class PredictionHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="fruit-history-test-")
        self.database_path = Path(self.temp_dir.name) / "history.sqlite3"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_idempotent_records_and_model_fruit_date_filters(self) -> None:
        inserted = record_prediction(
            model_name="custom_cnn",
            input_type="image",
            predicted_fruit="Apple",
            confidence=0.91,
            idempotency_key="image-event-1",
            input_digest="abc",
            database_path=self.database_path,
        )
        duplicate = record_prediction(
            model_name="custom_cnn",
            input_type="image",
            predicted_fruit="Apple",
            confidence=0.91,
            idempotency_key="image-event-1",
            input_digest="abc",
            database_path=self.database_path,
        )
        record_prediction(
            model_name="Decision Tree",
            input_type="numerical",
            predicted_fruit="Orange",
            confidence=0.82,
            idempotency_key="numeric-event-1",
            database_path=self.database_path,
        )

        self.assertTrue(inserted)
        self.assertFalse(duplicate)
        history = get_history(database_path=self.database_path)
        self.assertEqual(len(history), 2)
        today = history.iloc[0]["created_at"][:10]
        apples = get_history(
            start_date=today,
            end_date=today,
            model_names=["custom_cnn"],
            fruit_names=["Apple"],
            database_path=self.database_path,
        )
        self.assertEqual(len(apples), 1)
        self.assertEqual(apples.iloc[0]["input_type"], "image")
        models, fruits = list_filter_values(self.database_path)
        self.assertEqual(set(models), {"custom_cnn", "Decision Tree"})
        self.assertEqual(set(fruits), {"Apple", "Orange"})
        self.assertEqual(clear_history(self.database_path), 2)
        self.assertTrue(get_history(database_path=self.database_path).empty)

    def test_rejects_invalid_confidence_and_input_type(self) -> None:
        with self.assertRaises(ValueError):
            record_prediction(
                model_name="custom_cnn",
                input_type="unsupported",
                predicted_fruit="Apple",
                confidence=0.9,
                idempotency_key="event",
                database_path=self.database_path,
            )
        with self.assertRaises(ValueError):
            record_prediction(
                model_name="custom_cnn",
                input_type="image",
                predicted_fruit="Apple",
                confidence=1.1,
                idempotency_key="event",
                database_path=self.database_path,
            )


if __name__ == "__main__":
    unittest.main()
