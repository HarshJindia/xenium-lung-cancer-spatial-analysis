from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class TestApp(unittest.TestCase):
    def test_all_dashboard_views(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(path), default_timeout=30).run()
        self.assertEqual(len(at.exception), 0)
        for view in ["Clustering benchmark", "Expression ML", "Spatial morphology", "Image QC", "Overview"]:
            at.sidebar.radio[0].set_value(view).run()
            self.assertEqual(len(at.exception), 0, view)

    def test_empty_workflow_selection(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(path), default_timeout=30).run()
        at.sidebar.radio[0].set_value("Clustering benchmark").run()
        at.multiselect[0].set_value([]).run()
        self.assertEqual(len(at.exception), 0)
        self.assertGreater(len(at.warning), 0)
