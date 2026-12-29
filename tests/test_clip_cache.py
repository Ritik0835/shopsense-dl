import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient
from PIL import Image


class CatalogCacheTests(unittest.TestCase):
    def test_cache_reuse_and_rejection(self):
        transformers = MagicMock()
        model = transformers.CLIPModel.from_pretrained.return_value
        processor = transformers.CLIPProcessor.from_pretrained.return_value
        model.logit_scale = torch.tensor(10.).log()

        def tokenize(prompts, **kwargs):
            # The first row is a car, the last is a non-car.
            features = torch.zeros(len(prompts), 2)
            features[:, 0] = -1
            features[0] = torch.tensor([2., 0.])
            features[-1] = torch.tensor([0., 3.])
            model.get_text_features.return_value = SimpleNamespace(pooler_output=features)
            return {"input_ids": None, "attention_mask": None}

        processor.tokenizer.side_effect = tokenize
        model.get_image_features.side_effect = [torch.tensor([[4., 0.]]), torch.tensor([[0., 5.]])]
        with patch.dict(sys.modules, {"transformers": transformers}):
            from clip.app import CATALOG, app

        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        files = {"file": ("test.png", buf.getvalue())}
        with TestClient(app) as client:
            car = client.post("/cars", files=files).json()
            other = client.post("/cars", files=files).json()

        self.assertEqual(car["matches"][0]["car"], CATALOG[0])
        self.assertEqual(other["matches"], [])
        model.get_text_features.assert_called_once()
        self.assertEqual(model.get_image_features.call_count, 2)

    def test_make_hint_keeps_global_scores_and_warns_on_conflict(self):
        with patch.dict(sys.modules, {"transformers": MagicMock()}):
            from clip.app import CATALOG, rank_cars, app

        logits = torch.zeros(len(CATALOG) + 1)
        logits[0] = 10
        logits[1] = 9
        original = rank_cars(logits)
        filtered = rank_cars(logits, CATALOG[1]["make"])
        self.assertEqual(filtered["matches"][0], original["matches"][1])
        self.assertTrue(filtered["uncertain"])
        self.assertIn("different make", filtered["reasons"][0])
        self.assertTrue(all(m["car"]["make"] == CATALOG[1]["make"] for m in filtered["matches"]))
        logits[1] = 10
        self.assertIn("similar scores", rank_cars(logits)["reasons"][0])
        logits[-1] = 11
        self.assertEqual(rank_cars(logits, CATALOG[0]["make"])["matches"], [])
        with TestClient(app) as client:
            makes = client.get("/makes").json()["makes"]
            self.assertEqual(makes, sorted(set(c["make"] for c in CATALOG)))
            response = client.post("/cars", data={"make": "Unknown"}, files={"file": ("test", b"x")})
            self.assertEqual(response.status_code, 400)
