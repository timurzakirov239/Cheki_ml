from ultralytics import YOLO
from pathlib import Path
import cv2
import os


# корень проекта
ROOT = Path(r"D:\pythonProjects\Cheki")

# путь к обученной YOLO-2 (проверь, что имя папки совпадает: yolo_text_blocks)
MODEL_PATH = ROOT / "runs" / "yolo_text_blocks" / "weights" / "best.pt"

# ВХОД: картинка с чеком
# Вариант 1 — кроп от YOLO-1:
IMG_PATH = ROOT / "data" / "test" / "my_receipt_crop.jpg"
# Если хочешь проверить прямо на SROIE:
# IMG_PATH = ROOT / "data" / "processed" / "sroie_yolo2" / "images" / "val" / "X00016469670.jpg"

# куда сохранять результат
OUT_DIR = ROOT / "data" / "test" / "yolo2_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_IMG_BOXES = OUT_DIR / "text_boxes.jpg"   # чек с нарисованными боксами
CROPS_DIR = OUT_DIR / "crops"
CROPS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Загружаем модель YOLO-2
    model = YOLO(str(MODEL_PATH))

    # 2. Запускаем детекцию
    results = model(str(IMG_PATH))[0]

    # 3. Читаем исходное изображение
    img = cv2.imread(str(IMG_PATH))
    if img is None:
        print("Не удалось открыть изображение:", IMG_PATH)
        return

    if len(results.boxes) == 0:
        print("YOLO-2 не нашла ни одного текстового блока :(")
        return

    print("Найдено текстовых блоков:", len(results.boxes))

    regions = []

    # 4. Собираем все боксы (координаты + уверенность)
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())  # у нас 0 = text
        regions.append((y1, x1, x1, y1, x2, y2, conf, cls_id))

    # 5. Сортируем блоки сверху-вниз, слева-направо
    regions.sort(key=lambda r: (r[0], r[1]))

    # 6. Рисуем боксы и сохраняем кропы
    vis = img.copy()

    for idx, (_, _, x1, y1, x2, y2, conf, cls_id) in enumerate(regions, 1):
        # прямоугольник
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # подпись с уверенностью
        cv2.putText(
            vis,
            f"{conf:.2f}",
            (x1, max(y1 - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

        # вырезаем кроп текста
        crop = img[y1:y2, x1:x2].copy()
        crop_path = CROPS_DIR / f"text_block_{idx:02d}_conf{conf:.2f}.png"
        cv2.imwrite(str(crop_path), crop)
        print("Сохранил кроп:", crop_path)

    # 7. Сохраняем изображение с боксами
    cv2.imwrite(str(OUT_IMG_BOXES), vis)
    print("Сохранил изображение с боксами:", OUT_IMG_BOXES)
    print("Готово! Все кропы лежат в папке:", CROPS_DIR)


if __name__ == "__main__":
    main()
