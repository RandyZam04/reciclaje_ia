import cv2
from ultralytics import YOLO
from pathlib import Path
from datetime import datetime

# ==========================================
# CONFIGURACIÓN
# ==========================================

CAMARA = 1

MODELO = "models/best.pt"

UMBRAL_CONFIANZA = 0.60

CODIGOS = {
    "cardboard": 1,
    "glass": 2,
    "metal": 3,
    "paper": 4,
    "plastic": 5
}

CODIGO_A_CLASE = {
    1: "cardboard",
    2: "glass",
    3: "metal",
    4: "paper",
    5: "plastic"
}

CARPETA_CAPTURAS = Path("captures")
CARPETA_CORRECCIONES = Path("dataset_correcciones")

CARPETA_CAPTURAS.mkdir(parents=True, exist_ok=True)

for clase in CODIGOS:
    (CARPETA_CORRECCIONES / clase).mkdir(
        parents=True,
        exist_ok=True
    )

# ==========================================
# CARGAR MODELO
# ==========================================

modelo = YOLO(MODELO)

# ==========================================
# FUNCIONES
# ==========================================

def predecir(frame):
    resultados = modelo.predict(
        source=frame,
        imgsz=640,
        verbose=False
    )

    resultado = resultados[0]

    indice = resultado.probs.top1
    clase = resultado.names[indice]
    confianza = resultado.probs.top1conf.item()

    if confianza < UMBRAL_CONFIANZA:
        codigo = 0
    else:
        codigo = CODIGOS.get(clase, 0)

    return clase, confianza, codigo


def guardar_imagen(frame, carpeta, prefijo):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ruta = carpeta / f"{prefijo}_{timestamp}.jpg"

    cv2.imwrite(str(ruta), frame)

    return ruta


# ==========================================
# CÁMARA
# ==========================================

camara = cv2.VideoCapture(
    CAMARA,
    cv2.CAP_DSHOW
)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

print("\n======================================")
print("BASURERO IA - CAPTURA INTERACTIVA")
print("======================================")
print("S = Capturar y clasificar")
print("Q = Salir")
print()
print("Después de una predicción:")
print("C = La predicción fue correcta")
print("1 = Cardboard")
print("2 = Glass")
print("3 = Metal")
print("4 = Paper")
print("5 = Plastic")
print("======================================\n")

# ==========================================
# LOOP PRINCIPAL
# ==========================================

while True:

    ok, frame = camara.read()

    if not ok:
        print("No se pudo obtener imagen de la cámara.")
        break

    vista = frame.copy()

    cv2.putText(
        vista,
        "S = Capturar | Q = Salir",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Basurero IA",
        vista
    )

    tecla = cv2.waitKey(1) & 0xFF

    # ======================================
    # SALIR
    # ======================================

    if tecla == ord("q"):
        break

    # ======================================
    # CAPTURAR
    # ======================================

    elif tecla == ord("s"):

        clase, confianza, codigo = predecir(frame)

        print("\n--------------------------------------")
        print(f"Predicción: {clase}")
        print(f"Confianza: {confianza:.2%}")
        print(f"Código: {codigo}")

        if codigo == 0:
            print("Resultado: NO RECONOCIDO")
        else:
            print(
                f"Resultado válido: "
                f"{codigo} -> {clase}"
            )

        ruta_original = guardar_imagen(
            frame,
            CARPETA_CAPTURAS,
            "captura"
        )

        print(
            f"Imagen guardada: "
            f"{ruta_original}"
        )

        # ==================================
        # MOSTRAR RESULTADO
        # ==================================

        vista_resultado = frame.copy()

        texto = (
            f"{clase.upper()} "
            f"{confianza:.1%} "
            f"[Codigo {codigo}]"
        )

        cv2.putText(
            vista_resultado,
            texto,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        cv2.putText(
            vista_resultado,
            "C=Correcto | 1-5=Corregir",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Resultado",
            vista_resultado
        )

        # ==================================
        # ESPERAR VALIDACIÓN HUMANA
        # ==================================

        while True:

            tecla_revision = (
                cv2.waitKey(0) & 0xFF
            )

            # Predicción correcta
            if tecla_revision == ord("c"):

                print(
                    "Predicción confirmada "
                    "como correcta."
                )

                break

            # Corrección manual
            elif tecla_revision in [
                ord("1"),
                ord("2"),
                ord("3"),
                ord("4"),
                ord("5")
            ]:

                codigo_correcto = int(
                    chr(tecla_revision)
                )

                clase_correcta = (
                    CODIGO_A_CLASE[
                        codigo_correcto
                    ]
                )

                carpeta_destino = (
                    CARPETA_CORRECCIONES
                    / clase_correcta
                )

                ruta_correccion = guardar_imagen(
                    frame,
                    carpeta_destino,
                    "correccion"
                )

                print(
                    f"Corrección registrada: "
                    f"{clase_correcta}"
                )

                print(
                    f"Guardada en: "
                    f"{ruta_correccion}"
                )

                break

        cv2.destroyWindow("Resultado")

# ==========================================
# CERRAR
# ==========================================

camara.release()
cv2.destroyAllWindows()

print("\nPrograma finalizado.")