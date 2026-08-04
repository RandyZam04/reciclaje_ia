from ultralytics import YOLO


def main():

    # Modelo base de clasificación
    modelo = YOLO("yolo11n-cls.pt")

    modelo.train(

        data="dataset",

        epochs=50,

        imgsz=640,

        batch=32,

        workers=2,

        project="runs",

        name="basureroIA",

        pretrained=True,

        verbose=True

    )


if __name__ == "__main__":
    main()