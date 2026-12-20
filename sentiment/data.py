from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

MODEL = "distilbert-base-uncased"
MAX_LEN = 128


def get_loaders(n_train=3000, n_test=1000, batch_size=16):
    ds = load_dataset("stanfordnlp/imdb")
    # shuffle first: the raw IMDB split is sorted by label
    train = ds["train"].shuffle(seed=42).select(range(n_train))
    test = ds["test"].shuffle(seed=42).select(range(n_test))

    tok = AutoTokenizer.from_pretrained(MODEL)

    def encode(batch):
        return tok(batch["text"], truncation=True,
                   padding="max_length", max_length=MAX_LEN)

    cols = ["input_ids", "attention_mask", "label"]
    train = train.map(encode, batched=True).with_format("torch", columns=cols)
    test = test.map(encode, batched=True).with_format("torch", columns=cols)

    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(test, batch_size=batch_size), tok)
