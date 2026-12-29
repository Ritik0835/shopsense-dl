import unittest

import torch

from forecast.evaluation import evaluate, rollout


class EvaluationTests(unittest.TestCase):
    def test_predictions_feed_back_without_mutating_history(self):
        history = torch.tensor([[[1.], [2.]], [[4.], [5.]]])
        original = history.clone()
        result = rollout(lambda x: x[:, -1, :] + 1, history, 3)
        torch.testing.assert_close(result, torch.tensor([[3., 4., 5.], [6., 7., 8.]]))
        torch.testing.assert_close(history, original)

    def test_weekly_repeats_last_observed_week(self):
        history = torch.arange(30.).reshape(1, 30, 1)
        result = rollout(lambda x: x[:, -7, :], history, 14)
        torch.testing.assert_close(result, torch.arange(23., 30.).repeat(1, 2))

    def test_target_alignment_and_units(self):
        targets = torch.arange(15.).reshape(-1, 1)
        predictions = targets + torch.arange(14.)
        predictions[:2, 13] += torch.tensor([3., -4.])
        scores = evaluate(predictions, targets, std=2.)
        for h in (1, 3, 7):
            self.assertEqual(scores[h], {"count": 16 - h, "mae": 0, "rmse": 0})
        self.assertEqual(scores[14]["count"], 2)
        self.assertEqual(scores[14]["mae"], 7.)
        self.assertAlmostEqual(scores[14]["rmse"], 50 ** 0.5, places=5)
