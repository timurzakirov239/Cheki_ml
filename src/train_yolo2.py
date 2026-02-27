from ultralytics import YOLO
from pathlib import Path

ROOT = Path(r"D:\pythonProjects\Cheki")

DATA_YAML = ROOT / "data" / "processed" / "sroie_yolo2" / "data.yaml"


RUNS_DIR = ROOT / "runs"


def main():

    model = YOLO("yolo11n.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=5,
        imgsz=640,
        batch=4,
        project=str(RUNS_DIR),   # runs/
        name="yolo_text_blocks",
    )


if __name__ == "__main__":
    main()
