from ultralytics import YOLO


def main():

    modelo = YOLO("yolo11n-cls.pt")

    modelo.train(
        data="dataset",

        epochs=80,

        imgsz=640,

        batch=32,

        workers=2,

        project="runs/classify",

        name="basureroIA_V2",

        pretrained=True,

        patience=12,

        dropout=0.2,

        optimizer="AdamW",

        lr0=0.001,

        weight_decay=0.0005,

        degrees=10.0,

        translate=0.1,

        scale=0.15,

        fliplr=0.5,

        flipud=0.0,

        erasing=0.2,

        verbose=True
    )


if __name__ == "__main__":
    main()