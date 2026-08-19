from pathlib import Path
from sklearn.model_selection import train_test_split
from shutil import copy2
import random
import shutil

# ============================
# CONFIGURACIÓN
# ============================

ORIGEN = Path("dataset_originales/dataset_completo")
DESTINO = Path("dataset")

CLASES = [
    "plastic",
    "paper",
    "metal",
    "glass",
    "cardboard"
]

MAX_IMAGES_PER_CLASS = 1688

random.seed(42)

# ============================
# BORRAR DATASET ANTERIOR
# ============================

if DESTINO.exists():
    shutil.rmtree(DESTINO)

# ============================
# CREAR ESTRUCTURA
# ============================

for split in ["train", "valid", "test"]:

    for clase in CLASES:

        (DESTINO / split / clase).mkdir(
            parents=True,
            exist_ok=True
        )

# ============================
# PROCESAR CADA CLASE
# ============================

estadisticas = {}

for clase in CLASES:

    carpeta_origen = ORIGEN / clase

    if not carpeta_origen.exists():
        print(f"ADVERTENCIA: no existe {carpeta_origen}")
        continue

    imagenes = []

    for archivo in carpeta_origen.rglob("*"):

        if archivo.is_file() and archivo.suffix.lower() in [
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".webp"
        ]:
            imagenes.append(archivo)

    print(f"{clase}: {len(imagenes)} imágenes encontradas")

    random.shuffle(imagenes)

    # Limitar la cantidad para mantener equilibrio
    if len(imagenes) > MAX_IMAGES_PER_CLASS:
        imagenes = imagenes[:MAX_IMAGES_PER_CLASS]

    # Separación 80 / 10 / 10
    train, temp = train_test_split(
        imagenes,
        test_size=0.20,
        random_state=42
    )

    valid, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=42
    )

    splits = {
        "train": train,
        "valid": valid,
        "test": test
    }

    # ============================
    # COPIAR IMÁGENES
    # ============================

    for nombre_split, lista in splits.items():

        for i, imagen in enumerate(lista):

            nombre = f"{clase}_{i:05d}{imagen.suffix.lower()}"

            destino = DESTINO / nombre_split / clase / nombre

            copy2(imagen, destino)

    estadisticas[clase] = {
        "total": len(imagenes),
        "train": len(train),
        "valid": len(valid),
        "test": len(test)
    }

# ============================
# RESUMEN
# ============================

print("\n" + "=" * 70)
print("DATASET V2 GENERADO")
print("=" * 70)

for clase, datos in estadisticas.items():

    print(
        f"{clase:<12}"
        f" Total: {datos['total']:>4}"
        f" | Train: {datos['train']:>4}"
        f" | Valid: {datos['valid']:>4}"
        f" | Test: {datos['test']:>4}"
    )

print("\nProceso terminado correctamente.")