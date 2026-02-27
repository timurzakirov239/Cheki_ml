from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn

from crnn_model import CRNN, Alphabet  # важно: чтобы в crnn_model был Alphabet

# модель crnn ообучить надо

ROOT = Path(r"D:\pythonProjects\Cheki")

MODEL_PATH = ROOT / "models" / "crnn_rus_receipts_synth.pt"
IMG_PATH = ROOT / "data" / "processed" / "crnn_synth" / "images" / "000002.png"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_alphabet_from_chars(chars: str) -> Alphabet:
    """
    Восстанавливаем Alphabet из строки символов, сохранённой в чекпоинте.
    Индекс 0 — <BLANK>, остальные 1..N.
    """
    blank_idx = 0
    char2idx = {}
    idx2char = {blank_idx: "<BLANK>"}
    for i, ch in enumerate(chars, start=1):
        char2idx[ch] = i
        idx2char[i] = ch
    return Alphabet(chars=chars, char2idx=char2idx, idx2char=idx2char, blank_idx=blank_idx)


def preprocess_image_pil(image: Image.Image, img_height: int, max_width: int) -> torch.Tensor:
    """
    Тот же препроцесс, что и при обучении:
    - в градации серого
    - ресайз по высоте
    - паддинг по ширине до max_width
    - нормализация в [0,1]
    """
    if image.mode != "L":
        image = image.convert("L")

    w, h = image.size
    new_h = img_height
    new_w = int(w * (new_h / h))

    if new_w > max_width:
        new_w = max_width

    image = image.resize((new_w, new_h), Image.BILINEAR)

    canvas = Image.new("L", (max_width, img_height), 255)
    canvas.paste(image, (0, 0))

    img = np.array(canvas, dtype=np.float32) / 255.0
    img_tensor = torch.from_numpy(img).unsqueeze(0)  # (1, H, W)
    return img_tensor


def ctc_greedy_decode(logits: torch.Tensor, alphabet: Alphabet) -> str:
    """
    Простой greedy-декодер для CTC:
    logits: (T, C)
    """
    pred_indices = logits.argmax(dim=1).cpu().tolist()

    decoded_chars = []
    prev_idx = alphabet.blank_idx
    for idx in pred_indices:
        if idx != alphabet.blank_idx and idx != prev_idx:
            ch = alphabet.idx2char.get(idx, "")
            decoded_chars.append(ch)
        prev_idx = idx

    return "".join(decoded_chars)


def main():
    if not MODEL_PATH.exists():
        print("Модель не найдена:", MODEL_PATH)
        print("Сначала обучи модель и убедись, что путь правильный.")
        return

    if not IMG_PATH.exists():
        print("Картинка не найдена:", IMG_PATH)
        return

    print("Загружаю модель из", MODEL_PATH)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

    alphabet_chars = ckpt["alphabet"]
    img_height = ckpt.get("img_height", 32)
    max_width = ckpt.get("max_width", 256)

    alphabet = build_alphabet_from_chars(alphabet_chars)
    num_classes = len(alphabet.idx2char)

    model = CRNN(
        img_height=img_height,
        num_channels=1,
        num_classes=num_classes,
        hidden_size=256,
        num_layers=2,
    ).to(DEVICE)

    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # загружаем картинку строки
    image = Image.open(IMG_PATH)

    # если ты в обучении всё переводил в верхний регистр – можешь текст тоже приводить к upper()
    # но здесь у нас только картинка, так что просто препроцессим её:
    img_tensor = preprocess_image_pil(image, img_height, max_width)  # (1, H, W)
    img_tensor = img_tensor.unsqueeze(0).to(DEVICE)  # (B=1, C=1, H, W)

    with torch.no_grad():
        logits = model(img_tensor)   # (T, B=1, C)
        logits = logits[:, 0, :]     # (T, C)
        pred_text = ctc_greedy_decode(logits, alphabet)

    print("Предсказанный текст для", IMG_PATH.name, ":")
    print(pred_text)


if __name__ == "__main__":
    main()
