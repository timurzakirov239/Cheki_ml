from ultralytics import YOLO
from pathlib import Path
import cv2
import os

# ест елы первой


ROOT = Path(r"D:\pythonProjects\Cheki")

# обученной модели
MODEL_PATH = ROOT / "runs" / "yolo_receipts6" / "weights" / "best.pt"


IMG_PATH = ROOT / "data" / "test" / "10.jpg"

# куда сохранять результат
OUT_DIR = ROOT / "data" / "test"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_IMG_BOXES = OUT_DIR / "10_detected.jpg"
OUT_IMG_CROP = OUT_DIR / "10_crop.jpg"


def main():

    model = YOLO(str(MODEL_PATH))


    results = model(str(IMG_PATH))[0]


    img = cv2.imread(str(IMG_PATH))

    if img is None:
        print("Не удалось открыть изображение:", IMG_PATH)
        return

    if len(results.boxes) == 0:
        print("Модель не нашла чек на изображении :(")
        return


    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{cls_id}:{conf:.2f}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


    cv2.imwrite(str(OUT_IMG_BOXES), img)
    print("Сохранил изображение с рамками:", OUT_IMG_BOXES)


    best_idx = int(results.boxes.conf.argmax().cpu().numpy())
    best_box = results.boxes[best_idx]
    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)

    img_orig = cv2.imread(str(IMG_PATH))
    crop = img_orig[y1:y2, x1:x2].copy()
    cv2.imwrite(str(OUT_IMG_CROP), crop)
    print("Сохранил кроп чека:", OUT_IMG_CROP)


if __name__ == "__main__":
    main()
