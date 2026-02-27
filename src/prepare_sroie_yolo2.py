from pathlib import Path
import shutil
import cv2

#  Подгон данных для елы 2

# корень проекта
ROOT = Path(r"D:\pythonProjects\Cheki")

# исходный SROIE
SROIE_ROOT = ROOT / "data" / "raw" / "sroie_with_labels" / "SROIE2019"

# выходной YOLO-датасет
OUT_ROOT = ROOT / "data" / "processed" / "sroie_yolo2"


def ensure_dirs():
    for sub in [
        "images/train",
        "images/val",
        "labels/train",  #создаём нужные папки
        "labels/val",
    ]:
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True) # Создать промежуточные папки, если папка есть то не ругаемся


def quad_to_yolo_bbox(coords, img_w, img_h):
    """
    coords: список из 8 чисел [x1, y1, x2, y2, x3, y3, x4, y4]
    возвращает (x_center_norm, y_center_norm, w_norm, h_norm)
    """
    xs = coords[0::2]
    ys = coords[1::2]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    w = xmax - xmin
    h = ymax - ymin
    x_c = xmin + w / 2.0
    y_c = ymin + h / 2.0

    return x_c / img_w, y_c / img_h, w / img_w, h / img_h


def convert_split(split: str):
    """
    split: "train" или "test"
    train -> YOLO train
    test -> YOLO val
    """
    split_img_dir = SROIE_ROOT / split / "img"
    split_box_dir = SROIE_ROOT / split / "box"

    if split == "train":
        out_img_dir = OUT_ROOT / "images" / "train"
        out_lbl_dir = OUT_ROOT / "labels" / "train"
    else:
        out_img_dir = OUT_ROOT / "images" / "val"
        out_lbl_dir = OUT_ROOT / "labels" / "val"

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(split_img_dir.glob("*.jpg"))

    print(f"[{split}] Найдено изображений:", len(img_paths))

    for img_path in img_paths:
        stem = img_path.stem
        box_path = split_box_dir / f"{stem}.txt"

        if not box_path.exists():
            print(f"  [WARN] Нет box-файла для {img_path.name}")
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [WARN] Не удалось открыть изображение {img_path}")
            continue

        img_h, img_w = img.shape[:2]

        yolo_lines = []

        with open(box_path, "r", encoding="latin-1", errors="ignore") as f:

            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(",")
                if len(parts) < 9:
                    # должно быть минимум 8 чисел + текст
                    print(f"  [WARN] Странная строка в {box_path.name}: {line}")
                    continue

                try:
                    # первые 8 значений — координаты
                    coords = list(map(float, parts[:8]))
                except ValueError:
                    print(f"  [WARN] Не удалось распарсить координаты в {box_path.name}: {line}")
                    continue

                x_c, y_c, w_n, h_n = quad_to_yolo_bbox(coords, img_w, img_h)

                # один класс: 0 = text
                yolo_lines.append(f"0 {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}")

        if not yolo_lines:
            print(f"  [WARN] Нет валидных боксов для {img_path.name}")
            continue

        # сохраняем label
        out_label_path = out_lbl_dir / f"{stem}.txt"
        with open(out_label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines))

        # копируем картинку
        out_img_path = out_img_dir / img_path.name
        shutil.copy2(img_path, out_img_path)

    print(f"[{split}] Готово.")


def write_data_yaml():
    yaml_path = OUT_ROOT / "data.yaml"
    text = f"""path: {OUT_ROOT.as_posix()}

train: images/train
val: images/val

names:
  0: text
"""
    yaml_path.write_text(text, encoding="utf-8")
    print("Создан data.yaml:", yaml_path)


def main():
    ensure_dirs()
    convert_split("train")
    convert_split("test")
    write_data_yaml()


if __name__ == "__main__":
    main()
