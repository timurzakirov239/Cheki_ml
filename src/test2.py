from ultralytics import YOLO
from pathlib import Path
import cv2
import os
import numpy as np

# ёла 2 линии

ROOT = Path(r"D:\pythonProjects\Cheki")

MODEL_PATH = ROOT / "runs" / "yolo_text_blocks" / "weights" / "best.pt"


IMG_PATH = ROOT / "data" / "test" / "10_crop.jpg"


OUT_DIR = ROOT / "data" / "test" / "10_lines"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_IMG_LINES = OUT_DIR / "lines_boxes.jpg"
CROPS_DIR = OUT_DIR / "crops"
CROPS_DIR.mkdir(parents=True, exist_ok=True)


def group_boxes_into_lines(boxes, img_h):

    boxes_sorted = sorted(boxes, key=lambda b: (b[1], b[0]))

    lines = []
    for box in boxes_sorted:
        x1, y1, x2, y2, conf = box
        h = y2 - y1
        y_c = (y1 + y2) / 2

        placed = False

        for line in lines:
            # у линии возьм средний центр и среднюю высоту
            ys = [ (b[1] + b[3]) / 2 for b in line ]
            hs = [ (b[3] - b[1]) for b in line ]
            line_yc = np.mean(ys)
            line_h = np.mean(hs)

            # если центр по вертикали близко — считаем, что это та же строка
            if abs(y_c - line_yc) < 0.6 * max(line_h, h):
                line.append(box)
                placed = True
                break

        if not placed:
            lines.append([box])

    return lines


def main():
    model = YOLO(str(MODEL_PATH))

    results = model(str(IMG_PATH))[0]

    img = cv2.imread(str(IMG_PATH))
    if img is None:
        print("Не удалось открыть изображение:", IMG_PATH)
        return

    if len(results.boxes) == 0:
        print("YOLO-2 не нашла текстовых блоков")
        return

    # собираем боксы (по словам)
    word_boxes = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0].cpu().numpy())
        word_boxes.append((x1, y1, x2, y2, conf))

    print("Слов-боксов:", len(word_boxes))

    img_h, img_w = img.shape[:2]

    # группируем в строки
    lines = group_boxes_into_lines(word_boxes, img_h)
    print("Строк найдено:", len(lines))

    vis = img.copy()

    for idx, line in enumerate(lines, 1):
        xs1 = [b[0] for b in line]
        ys1 = [b[1] for b in line]
        xs2 = [b[2] for b in line]
        ys2 = [b[3] for b in line]

        x1 = min(xs1)
        y1 = min(ys1)
        x2 = max(xs2)
        y2 = max(ys2)

        # небольшой отступ
        pad = 2
        x1 = max(x1 - pad, 0)
        y1 = max(y1 - pad, 0)
        x2 = min(x2 + pad, img_w - 1)
        y2 = min(y2 + pad, img_h - 1)

        # линии тут
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            vis,
            f"line {idx}",
            (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )

        # сохраняем кроп целой строки
        crop = img[y1:y2, x1:x2].copy()
        crop_path = CROPS_DIR / f"line_{idx:02d}.png"
        cv2.imwrite(str(crop_path), crop)
        print("Сохранил строку:", crop_path)

    cv2.imwrite(str(OUT_IMG_LINES), vis)
    print("Сохранил изображение со строками:", OUT_IMG_LINES)
    print("Готово! Все кропы строк лежат в:", CROPS_DIR)


if __name__ == "__main__":
    main()
