# crnn_model.py

from dataclasses import dataclass
from typing import Dict
import torch
import torch.nn as nn

_RAW_ALPHABET = (
    " 0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    ".,:-_+/\\%()*\"'№#@"
)

_seen = set()
ALPHABET_CHARS = []
for ch in _RAW_ALPHABET:
    if ch not in _seen:
        _seen.add(ch)
        ALPHABET_CHARS.append(ch)
ALPHABET = "".join(ALPHABET_CHARS)


@dataclass
class Alphabet:
    chars: str
    char2idx: Dict[str, int]
    idx2char: Dict[int, str]
    blank_idx: int


def build_alphabet() -> Alphabet:
    blank_idx = 0
    char2idx = {}
    idx2char = {blank_idx: "<BLANK>"}

    for i, ch in enumerate(ALPHABET, start=1):
        char2idx[ch] = i
        idx2char[i] = ch

    return Alphabet(
        chars=ALPHABET,
        char2idx=char2idx,
        idx2char=idx2char,
        blank_idx=blank_idx,
    )


class CRNN(nn.Module):
    def __init__(
        self,
        img_height: int,
        num_channels: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.img_height = img_height

        self.cnn = nn.Sequential(
            nn.Conv2d(num_channels, 64, 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # H/2, W/2

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),  # H/4, W/4

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8, W/4

            nn.Conv2d(256, 512, 3, 1, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/16, W/4
        )

        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
        )

        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        features = self.cnn(x)  # (B, C, H', W')
        b, c, h, w = features.size()
        assert h == 1 or h == 2, f"Ожидал высоту признаков 1 или 2, получил {h}"
        if h > 1:
            features = features.mean(dim=2, keepdim=True)
        features = features.squeeze(2)      # (B, C, W)
        features = features.permute(2, 0, 1)  # (T=W, B, C)
        seq, _ = self.rnn(features)
        logits = self.fc(seq)
        return logits  # (T, B, num_classes)
