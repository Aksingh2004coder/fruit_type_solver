"""Regression checks for the original numerical prediction interface."""

import unittest

import model


class NumericalFrontendTests(unittest.TestCase):
    def test_all_original_numerical_models_still_predict(self) -> None:
        default = model.fruit_data[model.FEATURE_COLUMNS].median()
        for algorithm in (
            "Gaussian Naive Bayes",
            "Decision Tree",
            "Artificial Neural Network (ANN)",
        ):
            with self.subTest(algorithm=algorithm):
                fruit_name, probability = model.predict_fruit(
                    float(default["mass"]),
                    float(default["width"]),
                    float(default["height"]),
                    float(default["color_score"]),
                    algorithm,
                )
                self.assertIn(fruit_name, model.class_labels)
                self.assertGreaterEqual(probability, 0.0)
                self.assertLessEqual(probability, 1.0)


if __name__ == "__main__":
    unittest.main()
