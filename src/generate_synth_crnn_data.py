from pathlib import Path
import random
from PIL import Image, ImageDraw, ImageFont
import csv

ROOT = Path(r"D:\pythonProjects\Cheki")

OUT_DIR = ROOT / "data" / "processed" / "crnn_synth"
IMG_DIR = OUT_DIR / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)

LABELS_CSV = OUT_DIR / "labels.csv"

NUM_SAMPLES = 3000  # можно пока 3000–5000, потом увеличишь


PRODUCT_NAMES = [
    "ХЛЕБ БОРОДИНСКИЙ",
    "ХЛЕБ ПШЕНИЧНЫЙ",
    "МОЛОКО 3,2%",
    "МОЛОКО 2,5%",
    "СЫР РОССИЙСКИЙ",
    "СЫР ГОЛЛАНДСКИЙ",
    "СМЕТАНА 20%",
    "ЙОГУРТ КЛУБНИКА",
    "ЙОГУРТ ПЕРСИК",
    "КЕФИР 1%",
    "ЯЙЦА СТОЛОВЫЕ",
    "САХАР ПЕСОК",
    "СОЛЬ КАМЕННАЯ",
    "МАСЛО СЛИВОЧНОЕ",
    "МАСЛО ПОДСОЛНЕЧНОЕ",
    "КОЛБАСА ВАРЁНАЯ",
    "КОЛБАСА КОПЧЁНАЯ",
    "СОСИСКИ МОЛОЧНЫЕ",
    "ЧАЙ ЧЁРНЫЙ",
    "ЧАЙ ЗЕЛЁНЫЙ",
    "КОФЕ МОЛОТЫЙ",
    "КОФЕ РАСТВОРИМЫЙ",
    "ПЕЧЕНЬЕ САХАРНОЕ",
    "ПЕЧЕНЬЕ ОВСЯНОЕ",
    "ШОКОЛАД МОЛОЧНЫЙ",
    "ШОКОЛАД ТЁМНЫЙ",
    "ГРЕЧКА",
    "РИС КРУПА",
    "МАКАРОНЫ",
]

TOTAL_WORDS = ["ИТОГО", "СУММА", "К ОПЛАТЕ", "ВСЕГО К ОПЛАТЕ"]


def random_price():
    rub = random.randint(10, 999)
    kop = random.randint(0, 99)
    return f"{rub}.{kop:02d}"


def random_qty():
    if random.random() < 0.7:
        return f"{random.randint(1, 5)} шт"
    else:
        grams = random.choice([100, 200, 250, 300, 400, 500, 900])
        return f"{grams} г"


def random_product_line():
    name = random.choice(PRODUCT_NAMES)
    qty = random_qty()
    price = random_price()
    return f"{name} {qty} {price}"


def random_total_line():
    word = random.choice(TOTAL_WORDS)
    total = random_price()
    if random.random() < 0.5:
        return f"{word}: {total}"
    else:
        return f"{word} {total}"


def choose_line_text():
    p = random.random()
    if p < 0.75:
        return random_product_line()
    else:
        return random_total_line()


def get_font(size=24):
    try:
        return ImageFont.truetype("arial.ttf", size=size)
    except OSError:
        # запасной вариант, если нет arial.ttf
        return ImageFont.load_default()


def render_text_image(text: str, width=400, height=40):
    img = Image.new("L", (width, height), 255)  # белый фон
    draw = ImageDraw.Draw(img)
    font = get_font(size=24)
    x = 5
    y = 5
    draw.text((x, y), text, font=font, fill=0)  # чёрный текст
    return img


def main():
    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["filename", "text"])

        for i in range(NUM_SAMPLES):
            text = choose_line_text()
            img = render_text_image(text)

            filename = f"{i:06d}.png"
            img_path = IMG_DIR / filename
            img.save(img_path)

            writer.writerow([filename, text])

            if (i + 1) % 500 == 0:
                print(f"Сгенерировано {i+1}/{NUM_SAMPLES} строк")

    print("Готово! Датасет в", OUT_DIR)


if __name__ == "__main__":
    main()
