from pathlib import Path
from typing import List, Tuple
import csv
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from crnn_model import CRNN, build_alphabet


ROOT = Path(r"D:\pythonProjects\Cheki")

DATA_DIR = ROOT / "data" / "processed" / "crnn_synth"
IMG_DIR = DATA_DIR / "images"
LABELS_CSV = DATA_DIR / "labels.csv"

IMG_HEIGHT = 32
MAX_WIDTH = 256

BATCH_SIZE = 32
EPOCHS = 10      # можно начать с 3–5
LR = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LocalCRNNDataset(Dataset):
    def __init__(self, records, img_dir, alphabet, img_height=32, max_width=256):
        self.records = records          # список {filename, text}
        self.img_dir = img_dir
        self.alphabet = alphabet
        self.img_height = img_height
        self.max_width = max_width

    def __len__(self):
        return len(self.records)

    def _encode_text(self, text: str) -> torch.Tensor:
        indices: List[int] = []
        for ch in text:
            if ch in self.alphabet.char2idx:
                indices.append(self.alphabet.char2idx[ch])
        if len(indices) == 0:
            indices.append(self.alphabet.char2idx[" "])
        return torch.tensor(indices, dtype=torch.long)

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "L":
            image = image.convert("L")

        w, h = image.size
        new_h = self.img_height
        new_w = int(w * (new_h / h))

        if new_w > self.max_width:
            new_w = self.max_width

        image = image.resize((new_w, new_h), Image.BILINEAR)

        canvas = Image.new("L", (self.max_width, self.img_height), 255)
        canvas.paste(image, (0, 0))

        img = np.array(canvas, dtype=np.float32) / 255.0
        img = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
        return img

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        filename = rec["filename"]
        text = rec["text"]

        img_path = self.img_dir / filename
        image = Image.open(img_path)

        img_tensor = self._preprocess_image(image)
        target = self._encode_text(str(text))

        return img_tensor, target


def crnn_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]

    images = torch.stack(images, dim=0)
    target_lengths = torch.tensor([t.size(0) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets, dim=0)

    return images, targets_concat, target_lengths


def load_labels(labels_csv: Path):
    records = []
    with open(labels_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            records.append({"filename": row["filename"], "text": row["text"]})
    return records


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for images, targets, target_lengths in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        logits = model(images)  # (T, B, C)
        log_probs = logits.log_softmax(2)

        T, B, C = log_probs.size()
        input_lengths = torch.full(
            size=(B,), fill_value=T, dtype=torch.long, device=device
        )

        loss = criterion(log_probs, targets, input_lengths, target_lengths.to(device))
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
            size=(B,), fill_value=T, dtype=torch.long, device=device
        )

        loss = criterion(log_probs, targets, input_lengths, target_lengths.to(device))
        total_loss += loss.item() * B

    return total_loss / len(loader.dataset)


def main():
    print("Устройство:", DEVICE)

    if not LABELS_CSV.exists():
        print("Не найден labels.csv. Сначала запусти generate_synth_crnn_data.py")
        return

    records = load_labels(LABELS_CSV)
    print("Всего синтетических строк:", len(records))

    # train/val 90/10
    n = len(records)
    split = int(0.9 * n)
    train_records = records[:split]
    val_records = records[split:]

    alphabet = build_alphabet()
    num_classes = len(alphabet.idx2char)

    train_ds = LocalCRNNDataset(
        train_records,
        IMG_DIR,
        alphabet=alphabet,
        img_height=IMG_HEIGHT,
        max_width=MAX_WIDTH,
    )
    val_ds = LocalCRNNDataset(
        val_records,
        IMG_DIR,
        alphabet=alphabet,
        img_height=IMG_HEIGHT,
        max_width=MAX_WIDTH,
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

    criterion = nn.CTCLoss(blank=alphabet.blank_idx, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    save_dir = ROOT / "models"
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / "crnn_rus_receipts_synth2.pt"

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
