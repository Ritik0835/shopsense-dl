import torch.nn as nn


class SeqModel(nn.Module):
    def __init__(self, kind="lstm", hidden=64):
        super().__init__()
        cell = {"rnn": nn.RNN, "lstm": nn.LSTM}[kind]
        self.rnn = cell(1, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])
