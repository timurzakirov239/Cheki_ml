from ultralytics import YOLO
# Дообучил елу для нахождения чека и дальнейшей работы с ним

DATA_YAML = "D:\\pythonProjects\\Cheki\\data\\raw\\ocr_receipts_text_detection\\data.yaml"
RUNS_DIR = "D:\\pythonProjects\\Cheki\\runs"

def main():

    model = YOLO("yolo11n.pt")   # пока такую модель

    model.train(
        data=str(DATA_YAML),
        epochs=20,
        imgsz=640,
        batch=8,
        project=str(RUNS_DIR),
        name="yolo_receipts",
    )

if __name__ == "__main__":
    main()
