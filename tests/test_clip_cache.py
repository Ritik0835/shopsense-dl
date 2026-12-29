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
