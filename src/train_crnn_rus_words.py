from pathlib import Path
from typing import List, Tuple

import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from crnn_model import CRNN, build_alphabet


ROOT = Path(r"D:\pythonProjects\Cheki")

# где лежит распакованный датасет из Chebart/Transformer-Based-OCR
DATA_ROOT = ROOT / "data" / "raw" / "rus_words_ocr"

TRAIN_CSV = DATA_ROOT / "train.csv"
TEST_CSV = DATA_ROOT / "test.csv"

IMG_HEIGHT = 32
MAX_WIDTH = 256

BATCH_SIZE = 32
EPOCHS = 5        # можно потом поднять до 10–15
LR = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RussianWordsDataset(Dataset):
    """
    Датасет для картинок слов:
      - CSV: первый столбец = путь/имя файла, второй = текст
      - пути в CSV считаем относительными к IMAGES_ROOT
    """

    def __init__(
        self,
        csv_path: Path,
        images_root: Path,
        alphabet,
        img_height: int = 32,
        max_width: int = 256,
        max_samples: int | None = None,
    ):
        self.df = pd.read_csv(csv_path)

        if max_samples is not None and max_samples < len(self.df):
            self.df = self.df.sample(n=max_samples, random_state=42).reset_index(drop=True)

        self.images_root = images_root
        self.alphabet = alphabet
        self.img_height = img_height
        self.max_width = max_width

    def __len__(self):
        return len(self.df)

    def _encode_text(self, text: str) -> torch.Tensor:
        indices: List[int] = []
        for ch in text:
            if ch in self.alphabet.char2idx:
                indices.append(self.alphabet.char2idx[ch])
        if not indices:
            # если ничего не попало в алфавит — ставим хотя бы пробел
            indices.append(self.alphabet.char2idx[" "])
        return torch.tensor(indices, dtype=torch.long)

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        # переводим в градации серого
        if image.mode != "L":
            image = image.convert("L")

        w, h = image.size
        new_h = self.img_height
        new_w = int(w * (new_h / h))

        if new_w > self.max_width:
            new_w = self.max_width

        image = image.resize((new_w, new_h), Image.BILINEAR)

        # паддинг до (MAX_WIDTH, H)
        canvas = Image.new("L", (self.max_width, self.img_height), 255)
        canvas.paste(image, (0, 0))

        img = np.array(canvas, dtype=np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        return img

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]

        img_rel_path = str(row.iloc[0])   # 1-й столбец
        text = str(row.iloc[1])           # 2-й столбец

        img_path = self.images_root / img_rel_path
        image = Image.open(img_path)

        img_tensor = self._preprocess_image(image)
        target = self._encode_text(text)
        return img_tensor, target


def crnn_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]

    images = torch.stack(images, dim=0)
    target_lengths = torch.tensor([t.size(0) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)

    return images, targets_concat, target_lengths


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, targets, target_lengths in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        logits = model(images)           # (T, B, C)
        log_probs = logits.log_softmax(2)

        T, B, C = log_probs.size()
        input_lengths = torch.full(
            (B,), T, dtype=torch.long, device=device
        )

        loss = criterion(
            log_probs,
            targets,
            input_lengths,
            target_lengths.to(device),
        )
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * B

    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    for images, targets, target_lengths in loader:
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        log_probs = logits.log_softmax(2)

        T, B, C = log_probs.size()
        input_lengths = torch.full(
            (B,), T, dtype=torch.long, device=device
        )

        loss = criterion(
            log_probs,
            targets,
            input_lengths,
            target_lengths.to(device),
        )
        total_loss += loss.item() * B

    return total_loss / len(loader.dataset)


def main():
    print("Устройство:", DEVICE)

    alphabet = build_alphabet()
    num_classes = len(alphabet.idx2char)

    # тут важно: в CSV пути к картинкам должны быть относительными к DATA_ROOT
    train_ds = RussianWordsDataset(
        csv_path=TRAIN_CSV,
        images_root=DATA_ROOT,
        alphabet=alphabet,
        img_height=IMG_HEIGHT,
        max_width=MAX_WIDTH,
        max_samples=20_000,  # чтобы не убить CPU. Можно увеличить, если Д и CPU тянут.
    )

    val_ds = RussianWordsDataset(
        csv_path=TEST_CSV,
        images_root=DATA_ROOT,
        alphabet=alphabet,
        img_height=IMG_HEIGHT,
        max_width=MAX_WIDTH,
        max_samples=5_000,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        collate_fn=crnn_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=crnn_collate_fn,
    )

    model = CRNN(
        img_height=IMG_HEIGHT,
        num_channels=1,
        num_classes=num_classes,
        hidden_size=256,
        num_layers=2,
    ).to(DEVICE)

    criterion = nn.CTCLoss(
        blank=alphabet.blank_idx,
        zero_infinity=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    save_dir = ROOT / "models"
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / "crnn_rus_words.pt"

    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss = eval_epoch(model, val_loader, criterion, DEVICE)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "alphabet": alphabet.chars,
                    "img_height": IMG_HEIGHT,
                    "max_width": MAX_WIDTH,
                },
                model_path,
            )
            print("  -> лучшая модель сохранена в", model_path)


if __name__ == "__main__":
    main()
