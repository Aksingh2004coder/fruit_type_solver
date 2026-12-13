"""Streamlit integration checks for the image-recognition tab."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

from training.data_loader import DEFAULT_DATASET_ROOT


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class StreamlitImageTabTests(unittest.TestCase):
    def test_dashboard_and_sidebar_navigation_render(self) -> None:
        app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()

        self.assertFalse(app.exception)
        navigation = app.radio(key="main_navigation")
        self.assertEqual(navigation.value, "Overview Dashboard")
        self.assertEqual(
            navigation.options,
            [
                "Overview Dashboard",
                "Image Recognition",
                "Numerical Classification",
                "Batch Prediction",
                "Model Analytics",
                "Prediction History",
                "Dataset Explorer",
            ],
        )
        overview_metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(overview_metrics["Fruit images"], "9,331")
        self.assertEqual(overview_metrics["Supported fruit categories"], "10")
        self.assertEqual(overview_metrics["Machine learning models"], "5")
        self.assertEqual(overview_metrics["Deep learning models"], "2")
        self.assertNotIn("Numerical dataset", overview_metrics)
        app.radio(key="main_navigation").set_value("Image Recognition").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("file_uploader")), 1)
        self.assertEqual(
            app.selectbox(key="image_model_selection").options,
            ["MobileNetV2", "Custom CNN", "Compare Both"],
        )
        self.assertIn("Camera capture", app.radio(key="image_source_mode").options)
        app.radio(key="image_source_mode").set_value("Camera capture").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("camera_input")), 1)

        for page_name in (
            "Numerical Classification",
            "Batch Prediction",
            "Model Analytics",
            "Prediction History",
            "Dataset Explorer",
            "Overview Dashboard",
        ):
            with self.subTest(page=page_name):
                app.radio(key="main_navigation").set_value(page_name).run()
                self.assertFalse(app.exception)

        app.button(key="quick_access_batch_prediction").click().run()
        self.assertEqual(
            app.radio(key="main_navigation").value,
            "Batch Prediction",
        )

    def test_real_image_upload_runs_both_models_in_compare_mode(self) -> None:
        sample = next((DEFAULT_DATASET_ROOT / "train").glob("*/*.jpg"))
        app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
        app.radio(key="main_navigation").set_value("Image Recognition").run()
        app.file_uploader[0].upload(
            sample.name,
            sample.read_bytes(),
            "image/jpeg",
        ).run()
        app.button(key="classify_uploaded_fruit").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(
            sum(metric.label == "Predicted fruit" for metric in app.metric),
            1,
        )
        app.selectbox(key="image_model_selection").select("Compare Both").run()
        app.button(key="classify_uploaded_fruit").click().run()

        self.assertFalse(app.exception)
        self.assertEqual(
            sum(metric.label == "Predicted fruit" for metric in app.metric),
            2,
        )
        app.checkbox(key="show_gradcam_explanation").set_value(True).run()
        app.button(key="generate_gradcam_explanation").click().run()

        self.assertFalse(app.exception)
        download_labels = [button.label for button in app.get("download_button")]
        self.assertIn("Download Custom CNN overlay", download_labels)
        self.assertIn("Download MobileNetV2 overlay", download_labels)

    def test_invalid_uploaded_image_shows_readable_error(self) -> None:
        app = AppTest.from_file(str(APP_PATH), default_timeout=90).run()
        app.radio(key="main_navigation").set_value("Image Recognition").run()
        app.file_uploader[0].upload(
            "invalid.jpg",
            b"not a valid image",
            "image/jpeg",
        ).run()
        app.button(key="classify_uploaded_fruit").click().run()

        self.assertFalse(app.exception)
        self.assertTrue(
            any("valid JPG, JPEG, or PNG" in item.value for item in app.error)
        )


if __name__ == "__main__":
    unittest.main()
