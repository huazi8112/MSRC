from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn


class VanillaRNNClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            nonlinearity="tanh",
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, hidden = self.rnn(x)
        final_hidden = hidden[-1]
        logits = self.head(final_hidden).squeeze(-1)
        return logits


class VanillaLSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, (hidden, cell) = self.lstm(x)
        final_hidden = hidden[-1]
        logits = self.head(final_hidden).squeeze(-1)
        return logits


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(model_name: str, input_size: int, *, hidden_size: int, seed: int) -> nn.Module:
    set_torch_seed(seed)
    if model_name == "rnn":
        return VanillaRNNClassifier(input_size, hidden_size)
    if model_name == "lstm":
        return VanillaLSTMClassifier(input_size, hidden_size)
    raise ValueError(f"Unsupported model: {model_name}")
