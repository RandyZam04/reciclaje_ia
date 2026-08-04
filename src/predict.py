from ultralytics import YOLO

# Cargar el mejor modelo entrenado
modelo = YOLO("runs/classify/runs/basureroIA/weights/best.pt")

# Realizar la predicción
resultado = modelo.predict(
    source="assets/prueba.jpg",
    imgsz=640,
    conf=0.25
)

# Obtener probabilidades
probs = resultado[0].probs

# Clase predicha
indice = probs.top1
clase = resultado[0].names[indice]
confianza = probs.top1conf.item()

print("=" * 40)
print("RESULTADO")
print("=" * 40)
print(f"Clase: {clase}")
print(f"Confianza: {confianza:.2%}")

print("\nProbabilidades:")

for i, nombre in resultado[0].names.items():
    print(f"{nombre:<12}: {probs.data[i]:.2%}")