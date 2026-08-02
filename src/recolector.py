import cv2
from pathlib import Path

# ======================================
# CONFIGURACIÓN
# ======================================

CAMARA = 1

MATERIALES = {
    "p": "plastico",
    "v": "vidrio",
    "m": "metal",
    "c": "papel_carton"
}

material_actual = "plastico"

# ======================================
# FUNCIONES
# ======================================

def carpeta_material(material):

    carpeta = Path("dataset") / "train" / material

    carpeta.mkdir(parents=True, exist_ok=True)

    return carpeta


def siguiente_numero(material):

    carpeta = carpeta_material(material)

    archivos = sorted(carpeta.glob("*.jpg"))

    return len(archivos) + 1


contador = siguiente_numero(material_actual)

# ======================================
# CÁMARA
# ======================================

cam = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)

if not cam.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

# ======================================
# LOOP PRINCIPAL
# ======================================

while True:

    ok, frame = cam.read()

    if not ok:
        break

    vista = frame.copy()

    cv2.putText(
        vista,
        f"Material: {material_actual.upper()}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        vista,
        f"Siguiente: {contador:04}.jpg",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )

    cv2.putText(
        vista,
        "P Plastico | V Vidrio | M Metal | C Papel",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0,255,255),
        2
    )

    cv2.putText(
        vista,
        "S Guardar | Q Salir",
        (20,155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0,255,255),
        2
    )

    cv2.imshow("Recolector Basurero IA", vista)

    tecla = cv2.waitKey(1) & 0xFF

    if tecla == ord("q"):
        break

    elif tecla == ord("s"):

        carpeta = carpeta_material(material_actual)

        ruta = carpeta / f"{contador:04}.jpg"

        cv2.imwrite(str(ruta), frame)

        print(f"Guardado -> {ruta}")

        contador += 1

    else:

        try:

            tecla_char = chr(tecla).lower()

            if tecla_char in MATERIALES:

                material_actual = MATERIALES[tecla_char]

                contador = siguiente_numero(material_actual)

                print(f"Material cambiado a {material_actual.upper()}")

        except:

            pass

cam.release()
cv2.destroyAllWindows()