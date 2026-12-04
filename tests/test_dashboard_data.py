import unittest

from dashboard_data import confusion_scores, load_results, validate_results


class TestAggregateData(unittest.TestCase):
    def setUp(self):
        self.tables = load_results()

    def test_all_configurations_are_present(self):
        df = self.tables["resolution"]
        self.assertEqual(len(df), 20)
        self.assertEqual(df["Method"].nunique(), 5)
        self.assertEqual(set(df["Resolution"]), {0.3, 0.6, 0.8, 1.0})

    def test_image_split_and_metrics(self):
        split = self.tables["image_splits"]
        self.assertEqual(split[["Not_flagged", "Flagged"]].to_numpy().sum(), 242991)
        cnn = self.tables["image_qc"].set_index("Model").loc["CNN"]
        self.assertEqual(cnn.Test_cells, 36868)
        self.assertEqual(cnn.TP, 141)
        self.assertGreater(cnn.Average_precision, 0.19)

    def test_confusion_scores_on_small_example(self):
        precision, recall, f1 = confusion_scores(90, 10, 5, 5)
        self.assertAlmostEqual(precision, 1 / 3)
        self.assertAlmostEqual(recall, 0.5)
        self.assertAlmostEqual(f1, 0.4)
        self.assertEqual(confusion_scores(100, 0, 0, 0), (0.0, 0.0, 0.0))

    def test_invalid_counts_rejected(self):
        self.tables["image_qc"].loc[0, "TN"] += 1
        with self.assertRaises(ValueError):
            validate_results(self.tables)


if __name__ == "__main__":
    unittest.main()
