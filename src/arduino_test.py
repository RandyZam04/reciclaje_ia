import cv2
import serial
import time

from ultralytics import YOLO
from pathlib import Path
from datetime import datetime


# ==========================================
# CONFIGURACIÓN
# ==========================================

CAMARA = 1

MODELO = "models/best.pt"

UMBRAL_CONFIANZA = 0.85

PUERTO_ARDUINO = "COM9"
BAUDRATE = 9600


CODIGOS = {
    "cardboard": 1,
    "glass": 2,
    "metal": 3,
    "paper": 4,
    "plastic": 5
}


CARPETA_CAPTURAS = Path("captures")

CARPETA_CAPTURAS.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# CONECTAR ARDUINO
# ==========================================

print("Conectando con Arduino...")

arduino = serial.Serial(
    port=PUERTO_ARDUINO,
    baudrate=BAUDRATE,
    timeout=1
)

# Arduino puede reiniciarse al abrir Serial
time.sleep(2)

print(
    f"Arduino conectado en "
    f"{PUERTO_ARDUINO}"
)


# ==========================================
# CARGAR MODELO
# ==========================================

print("Cargando modelo...")

modelo = YOLO(MODELO)

print("Modelo cargado correctamente.")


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

    confianza = (
        resultado.probs
        .top1conf
        .item()
    )

    if confianza < UMBRAL_CONFIANZA:
        codigo = 0
    else:
        codigo = CODIGOS.get(
            clase,
            0
        )

    return clase, confianza, codigo


def guardar_imagen(
    frame,
    carpeta,
    prefijo
):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    ruta = (
        carpeta
        / f"{prefijo}_{timestamp}.jpg"
    )

    cv2.imwrite(
        str(ruta),
        frame
    )

    return ruta


def enviar_codigo(codigo):

    mensaje = f"{codigo}\n"

    arduino.write(
        mensaje.encode("utf-8")
    )

    print(
        f"Enviado al Arduino: {codigo}"
    )


# ==========================================
# ABRIR CÁMARA
# ==========================================

print("Abriendo cámara...")

camara = cv2.VideoCapture(
    CAMARA,
    cv2.CAP_DSHOW
)

if not camara.isOpened():

    print(
        "No se pudo abrir la cámara."
    )

    arduino.close()

    exit()


print("\n======================================")
print("BASURERO IA")
print("======================================")
print("Arduino conectado")
print("Cámara activa")
print("Modelo cargado")
print()
print("Esperando objeto...")
print("Q = Salir")
print("======================================\n")


# ==========================================
# LOOP PRINCIPAL
# ==========================================

while True:

    # --------------------------------------
    # LEER CÁMARA
    # --------------------------------------

    ok, frame = camara.read()

    if not ok:

        print(
            "No se pudo obtener imagen "
            "de la cámara."
        )

        break


    # --------------------------------------
    # MOSTRAR CÁMARA
    # --------------------------------------

    vista = frame.copy()

    cv2.putText(
        vista,
        "Esperando objeto...",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        vista,
        "Q = Salir",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Basurero IA",
        vista
    )


    # --------------------------------------
    # SALIR
    # --------------------------------------

    tecla = (
        cv2.waitKey(1)
        & 0xFF
    )

    if tecla == ord("q"):
        break


    # --------------------------------------
    # LEER ARDUINO
    # --------------------------------------

    if arduino.in_waiting > 0:

        mensaje = (
            arduino
            .readline()
            .decode(
                "utf-8",
                errors="ignore"
            )
            .strip()
        )

        if mensaje:

            print(
                f"Arduino: {mensaje}"
            )


        # ==================================
        # ARDUINO SOLICITA FOTO
        # ==================================

        if mensaje == "FOTO":

            print(
                "\n=============================="
            )

            print(
                "OBJETO DETECTADO"
            )

            print(
                "Capturando imagen..."
            )


            # ==============================
            # GUARDAR FOTO
            # ==============================

            ruta = guardar_imagen(
                frame,
                CARPETA_CAPTURAS,
                "captura"
            )

            print(
                f"Imagen guardada: {ruta}"
            )


            # ==============================
            # IA
            # ==============================

            print(
                "Clasificando..."
            )

            clase, confianza, codigo = (
                predecir(frame)
            )


            print(
                f"Predicción: {clase}"
            )

            print(
                f"Confianza: "
                f"{confianza:.2%}"
            )

            print(
                f"Código: {codigo}"
            )


            # ==============================
            # MOSTRAR RESULTADO
            # ==============================

            resultado_visual = (
                frame.copy()
            )

            if codigo == 0:

                texto = (
                    f"NO RECONOCIDO "
                    f"{confianza:.1%}"
                )

            else:

                texto = (
                    f"{clase.upper()} "
                    f"{confianza:.1%} "
                    f"[{codigo}]"
                )


            cv2.putText(
                resultado_visual,
                texto,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "Resultado",
                resultado_visual
            )


            # ==============================
            # ENVIAR AL ARDUINO
            # ==============================

            enviar_codigo(
                codigo
            )


            if codigo == 0:

                print(
                    "Resultado no reconocido."
                )

            else:

                print(
                    f"Resultado enviado: "
                    f"{codigo} -> {clase}"
                )


            print(
                "==============================\n"
            )


# ==========================================
# CERRAR
# ==========================================

camara.release()

cv2.destroyAllWindows()

arduino.close()

print(
    "\nPrograma finalizado."
)