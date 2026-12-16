from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from utils import database


ROOT = Path(__file__).resolve().parents[1]


class PageTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        database_patch = patch.object(
            database, "DATABASE_PATH",
            Path(temporary_directory.name) / "history.db"
        )
        database_patch.start()
        self.addCleanup(database_patch.stop)
        database.create_prediction_table()

    def open_page(self, number):
        page = next((ROOT / "pages").glob(f"{number}_*.py"))
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.switch_page(page.relative_to(ROOT).as_posix()).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error, [error.value for error in app.error])
        return app

    def test_prediction_forms_and_history(self):
        for number, disease in [
            (1, "Diabetes"),
            (2, "Heart Disease"),
            (3, "Kidney Disease"),
            (4, "Liver Disease"),
            (5, "Parkinson's Disease"),
        ]:
            with self.subTest(disease=disease):
                app = self.open_page(number)
                self.assertFalse(app.button[0].disabled)
                previous_count = len(database.get_prediction_history())
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(database.get_prediction_history()), previous_count)

                expected_probability = None
                if number == 4:
                    app.selectbox(key="liver_history_Gender").select("Female")
                    app.number_input(key="liver_clinical_Total_Bilirubin").set_value(2.0)
                    metadata = joblib.load(ROOT / "models/liver_model_metadata.pkl")
                    values = {
                        field: app.number_input(
                            key=f"liver_{'history' if field == 'Age' else 'clinical'}_{field}"
                        ).value
                        for field in metadata["numerical_columns"]
                    }
                    values["Gender"] = "Female"
                    model = joblib.load(ROOT / "models/liver_model.pkl")
                    expected_probability = model.predict_proba(
                        pd.DataFrame([values], columns=metadata["feature_columns"])
                    )[0, list(model.classes_).index(1)]

                app.text_input[0].set_value("Regression test")
                app.checkbox[0].check()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                history = database.get_prediction_history()
                self.assertEqual(len(history), previous_count + 1)
                self.assertEqual(history.iloc[0]["disease"], disease)
                self.assertEqual(history.iloc[0]["patient_name"], "Regression test")
                self.assertTrue(0 <= history.iloc[0]["probability"] <= 1)
                self.assertTrue(any(metric.label == "Prediction Confidence" for metric in app.metric))
                self.assertTrue(any(metric.label == "Lower-Risk Probability" for metric in app.metric))
                self.assertEqual(len(app.get("plotly_chart")), 1)
                if expected_probability is not None:
                    self.assertAlmostEqual(history.iloc[0]["probability"], expected_probability)

    def test_analytics_small_record_counts(self):
        for count in (1, 5, 6):
            with self.subTest(count=count):
                database.clear_prediction_history()
                for _ in range(count):
                    database.save_prediction("Test", "Liver Disease", "Test", 0.2, "Low Risk")
                app = self.open_page(7)
                self.assertEqual(app.metric[0].value, str(count))
                self.assertEqual(len(app.dataframe[-1].value), count)

    def test_history_search_is_literal(self):
        database.save_prediction("Patient [1]", "Liver Disease", "Test", 0.2, "Low Risk")
        database.save_prediction("Other", "Kidney Disease", "Test", 0.2, "Low Risk")
        app = self.open_page(6)
        app.text_input[0].set_value("[").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value["Patient Name / ID"].tolist(), ["Patient [1]"])

    def test_liver_result_survives_database_failure(self):
        app = self.open_page(4)
        with patch.object(database, "save_prediction", side_effect=OSError("Test write failure")):
            app.checkbox[0].check()
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Test write failure" in warning.value for warning in app.warning))
        self.assertTrue(any(metric.label == "Estimated Liver Disease Risk" for metric in app.metric))
        self.assertTrue(database.get_prediction_history().empty)


if __name__ == "__main__":
    unittest.main()
