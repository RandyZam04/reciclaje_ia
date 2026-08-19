from ultralytics import YOLO

# ==========================================
# CONFIGURACIÓN
# ==========================================

MODELO = "runs/classify/runs/classify/basureroIA_V2/weights/best.pt"
IMAGEN = "assets/papel2.jpg"

# ==========================================
# CARGAR MODELO
# ==========================================

modelo = YOLO(MODELO)

# ==========================================
# PREDICCIÓN
# ==========================================

resultados = modelo.predict(
    source=IMAGEN,
    imgsz=640,
    verbose=False
)

resultado = resultados[0]

probs = resultado.probs

indice = probs.top1
clase = resultado.names[indice]
confianza = probs.top1conf.item()

# ==========================================
# RESULTADO PRINCIPAL
# ==========================================

print("=" * 50)
print("RESULTADO DE LA PREDICCIÓN")
print("=" * 50)

print(f"Clase predicha: {clase}")
print(f"Confianza: {confianza:.2%}")

# ==========================================
# TODAS LAS PROBABILIDADES
# ==========================================

print("\nProbabilidades por clase:")

for i, nombre in resultado.names.items():

    probabilidad = float(probs.data[i])

    print(
        f"{nombre:<12}: "
        f"{probabilidad:.2%}"
    )

print("=" * 50)