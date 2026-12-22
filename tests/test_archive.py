"""Small offline archive checks. Never open workbooks or start a model."""

import json
import unittest
from pathlib import Path

import pandas as pd

from src.data.data_loader import ReadinessDataLoader

ROOT = Path(__file__).resolve().parents[1]


class ArchiveChecks(unittest.TestCase):
    def test_notebook_sources_have_no_saved_results(self):
        notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(notebooks), 8)
        for path in notebooks:
            notebook = json.loads(path.read_text(encoding="utf-8"))
            with self.subTest(notebook=path.name):
                self.assertNotIn("widgets", notebook["metadata"])
                for cell in notebook["cells"]:
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        self.assertIsNone(cell["execution_count"])

    def test_lags_and_splits_on_synthetic_panel(self):
        # Skip the constructor because it reads the confidential workbook.
        loader = object.__new__(ReadinessDataLoader)
        panel = pd.DataFrame(
            [(player, day, 100 * player + day)
             for day in range(1, 11)
             for player in (1, 2)],
            columns=["Player ID", "Date", "score"],
        )
        panel["Date"] = pd.to_datetime(panel["Date"], unit="D", origin="2020-01-01")
        lagged = loader._create_lag_features(panel.iloc[::-1], ["score"], lag=1)
        for player, rows in lagged.groupby("Player ID"):
            self.assertTrue(pd.isna(rows["score_t-1"].iloc[0]))
            self.assertEqual(rows["score_t-1"].iloc[1], 100 * player + 1)
        train, val, test = loader._temporal_split(lagged, test_size=0.2, val_size=0.2)
        self.assertEqual([len(x) for x in (train, val, test)], [12, 4, 4])
        self.assertLess(train["Date"].max(), val["Date"].min())
        self.assertLess(val["Date"].max(), test["Date"].min())
