from ultralytics import YOLO

def main():

    model = YOLO("yolov8n-seg.pt")

    # Train
    results = model.train(
        data="data/dataset.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        project="runs",
        name="OpenCalc",
        exist_ok=True,
        pretrained=True,
        cache=True,
        verbose=True
    )

    return results


if __name__ == "__main__":
    main()