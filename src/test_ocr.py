from pathlib import Path

import cv2
import easyocr
import numpy as np


# === ПУТЬ К КАРТИНКЕ ДЛЯ ТЕСТА ===
# Поставь сюда свой чек или любую картинку с текстом
IMG_PATH = Path(r"D:\pythonProjects\Cheki\data\test\yolo2_lines\crops\line_05.png")


def preprocess_for_ocr(crop_bgr):
    """
    Предобработка фрагмента изображения перед OCR:
    - перевод в ч/б
    - увеличение в 2 раза
    - сглаживание
    - адаптивная бинаризация
    Возвращает изображение в формате RGB (np.array), готовое для easyocr.
    """
    # 1) BGR -> Grayscale (ч/б)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    # 2) Увеличиваем в 2 раза по обеим осям
    scaled = cv2.resize(
        gray,
        None,
        fx=4.0,
        fy=4.0,
        interpolation=cv2.INTER_CUBIC,  # лучше для увеличения
    )

    # 3) Немного сгладить шум
    blur = cv2.GaussianBlur(scaled, (3, 3), 0)

    # 4) Адаптивная бинаризация (фон -> белый, текст -> чёрный)
    th = cv2.adaptiveThreshold(
        blur,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_MEAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=31,  # размер окна для адаптивного порога
        C=10,          # смещение порога
    )

    # Если вдруг фон у тебя чёрный, а текст белый — можно инвертировать:
    # th = cv2.bitwise_not(th)

    # EasyOCR нормально работает и с grayscale, и с RGB.
    # Преобразуем в RGB для универсальности.
    proc_rgb = cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)
    return proc_rgb


def main():
    # 1. Проверяем, что файл существует
    if not IMG_PATH.exists():
        print("Файл не найден:", IMG_PATH)
        print("Положи картинку чека туда или измени путь IMG_PATH в скрипте.")
        return

    # 2. Загружаем изображение
    img_bgr = cv2.imread(str(IMG_PATH))
    if img_bgr is None:
        print("Не удалось открыть изображение:", IMG_PATH)
        return

    # 3. Предобработка изображения для OCR
    proc_rgb = preprocess_for_ocr(img_bgr)

    # 4. Инициализируем EasyOCR
    # При первом запуске может что-то докачать (модели)
    print("Инициализирую EasyOCR (ru + en)...")
    reader = easyocr.Reader(['en'])

    # 5. Распознаём текст
    print("Распознаю текст...")
    # detail=1 -> (bbox, text, conf)
    results = reader.readtext(proc_rgb, detail=1, paragraph=False)

    if not results:
        print("Текст не найден.")
        return

    # 6. Выводим результаты
    for i, (bbox, text, conf) in enumerate(results, start=1):
        print(f"[{i}] conf={conf:.3f} | {text}")

    # (по желанию) Можно сохранить предобработанную картинку, чтобы посмотреть глазами:
    # out_path = IMG_PATH.with_name(IMG_PATH.stem + "_preprocessed.png")
    # cv2.imwrite(str(out_path), cv2.cvtColor(proc_rgb, cv2.COLOR_RGB2BGR))
    # print("Сохранена предобработанная картинка:", out_path)


if __name__ == "__main__":
    main()
