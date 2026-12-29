import random
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"


def split_reviews(lines):
    unique = {}
    for line in lines:
        text, label = line.rsplit("\t", 1)
        key = " ".join(text.casefold().split())
        unique.setdefault(key, (text.strip(), int(label)))

    rng = random.Random(42)
    train, test = [], []
    for label in (0, 1):
        rows = [row for row in unique.values() if row[1] == label]
        rng.shuffle(rows)
        test.extend(rows[:100])
        train.extend(rows[100:])
    return train, test


def get_loaders(checkpoint=MODEL):
    path = Path("data/amazon-sentences.zip")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=60) as response:
            path.write_bytes(response.read())
    with ZipFile(path) as archive:
        raw = archive.read("sentiment labelled sentences/amazon_cells_labelled.txt")
    train, test = split_reviews(raw.decode().splitlines())
    tok = AutoTokenizer.from_pretrained(checkpoint)

    def encode(rows):
        texts, labels = zip(*rows)
        batch = tok(list(texts), truncation=True, padding=True, max_length=128, return_tensors="pt")
        batch["labels"] = torch.tensor(labels)
        return batch

    return (DataLoader(train, batch_size=16, shuffle=True, collate_fn=encode),
            DataLoader(test, batch_size=16, collate_fn=encode), tok)
