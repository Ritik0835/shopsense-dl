import unittest
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from forecast.data import get_data, load_series
from forecast.prepare_retail import aggregate


class RetailTests(unittest.TestCase):
    def test_calendar_and_gross_sales(self):
        day = datetime(2010, 12, 1)
        rows = [
            ("A", "", "", 3, day, 1.10),
            ("A", "", "", 1, day, 2.11),
            ("C123", "", "", 1, day, 100),
            ("B", "", "", -1, day, 30),
            ("B", "", "", 2, day, -1),
            ("D", "", "", 1, datetime(2011, 12, 9), 150),
        ]
        totals = list(aggregate(rows))
        self.assertEqual(len(totals), 373)
        self.assertEqual(totals[0][1], Decimal("5.41"))
        self.assertTrue(all(amount == 0 for _, amount in totals[1:]))

    def test_missing_day(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.csv"
            path.write_text("date,sales\n2011-01-01,4\n2011-01-03,8\n")
            with self.assertRaisesRegex(ValueError, "consecutive"):
                load_series(path)

    def test_first_forecast_uses_training_history_only(self):
        sales = load_series()
        _, windows, targets, mean, std = get_data()
        cut = int(0.8 * len(sales))
        self.assertEqual(len(targets), 75)
        self.assertEqual(mean, sales[:cut].mean())
        self.assertEqual(std, sales[:cut].std())
        np.testing.assert_allclose(windows[0, :, 0].numpy() * std + mean,
                                   sales[cut - 30:cut], atol=0.01)
        np.testing.assert_allclose(targets[:, 0].numpy() * std + mean, sales[cut:], atol=0.01)
