"""Reproducibility and artifact tests for numerical cross-validation."""

from pathlib import Path
import tempfile
import unittest

from modules.numerical_evaluation import (
    DATA_PATH,
    MODEL_NAMES,
    evaluate_cross_validation,
    save_evaluation_artifacts,
)


class NumericalEvaluationTests(unittest.TestCase):
    def test_five_fold_metrics_and_artifacts_use_all_three_models(self) -> None:
        results, fold_rows = evaluate_cross_validation(
            DATA_PATH,
            permutation_repeats=2,
        )
        metadata = results["metadata"]
        models = results["models"]

        self.assertEqual(metadata["sample_count"], 59)
        self.assertEqual(metadata["fold_count"], 5)
        self.assertEqual(metadata["random_state"], 42)
        self.assertTrue(metadata["same_folds_for_all_models"])
        self.assertTrue(
            metadata["imputation_and_scaling_fit_within_each_training_fold"]
        )
        self.assertEqual(tuple(models), MODEL_NAMES)
        self.assertEqual(len(fold_rows), 15)

        for model_name in MODEL_NAMES:
            model_result = models[model_name]
            self.assertEqual(
                [fold["fold"] for fold in model_result["folds"]],
                [1, 2, 3, 4, 5],
            )
            self.assertEqual(len(model_result["feature_importance"]), 4)
            self.assertAlmostEqual(
                model_result["mean_accuracy"],
                model_result["mean_validation_accuracy"],
            )
            self.assertTrue(
                all(
                    0.0 <= fold["training_accuracy"] <= 1.0
                    and 0.0 <= fold["validation_accuracy"] <= 1.0
                    for fold in model_result["folds"]
                )
            )

        with tempfile.TemporaryDirectory(prefix="numerical-evaluation-") as directory:
            paths = save_evaluation_artifacts(
                results,
                fold_rows,
                Path(directory),
            )
            self.assertEqual(len(paths), 5)
            self.assertTrue(all(path.is_file() for path in paths.values()))


if __name__ == "__main__":
    unittest.main()
