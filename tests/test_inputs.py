import io
import sys
import unittest
from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient
from fastapi import UploadFile
from PIL import Image

from base.image_input import MAX_BYTES, read_image
from forecast import model


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the real routes without downloading weights.
        with patch.dict(sys.modules, {"model": model}), patch(
            "torch.load", side_effect=lambda path, **kw: model.SeqModel(path.stem).state_dict()
        ):
            from forecast.app import app
            cls.forecast = TestClient(app)

        transformers = MagicMock()
        tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
        tokenizer.side_effect = lambda text, **kw: {"input_ids": [0] * (len(text.split()) + 2)}
        classifier = transformers.AutoModelForSequenceClassification.from_pretrained.return_value
        classifier.return_value.logits = torch.tensor([[0., 1.]])
        with patch.dict(sys.modules, {"transformers": transformers}):
            from sentiment.app import app
            cls.sentiment = TestClient(app)
            from clip.app import app
            cls.clip = TestClient(app)

    def test_history(self):
        for history, status in [([1] * 29, 400), ([1] * 31, 400), (["NaN"] * 30, 422)]:
            result = self.forecast.post("/forecast", json={"history": history})
            self.assertEqual(result.status_code, status)

    def test_horizons(self):
        for days in (0, 1, 14, 15, 1.5):
            result = self.forecast.post("/forecast", json={"history": [100] * 30, "days": days})
            if days in (1, 14):
                self.assertEqual(len(result.json()["forecast"]), days)
            else:
                self.assertEqual(result.status_code, 422)

    def test_invalid_reviews(self):
        for text in ("", "  \n ", "x" * 5001):
            self.assertEqual(self.sentiment.post("/sentiment", json={"text": text}).status_code, 422)

    def test_token_boundary(self):
        for count in (126, 127):
            result = self.sentiment.post("/sentiment", json={"text": "word " * count})
            self.assertEqual(result.json()["truncated"], count == 127)

    def test_invalid_images(self):
        for route in ("/classify", "/cars"):
            for content, status in [(b"invalid", 400), (bytes(MAX_BYTES + 1), 413)]:
                result = self.clip.post(route, files={"file": ("photo.jpg", content)})
                self.assertEqual(result.status_code, status)

    def test_valid_image(self):
        buf = io.BytesIO()
        Image.new("L", (4, 4)).save(buf, format="PNG")
        image = read_image(UploadFile(buf, size=buf.tell()))
        self.assertEqual((image.mode, image.size), ("RGB", (4, 4)))

    def test_pixel_limit(self):
        buf = io.BytesIO()
        Image.new("L", (4, 4)).save(buf, format="PNG")
        with patch("base.image_input.MAX_PIXELS", 15):
            result = self.clip.post("/cars", files={"file": ("image.png", buf.getvalue())})
        self.assertEqual(result.status_code, 413)
