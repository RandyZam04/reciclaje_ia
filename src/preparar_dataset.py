from pathlib import Path
from sklearn.model_selection import train_test_split
from shutil import copy2
import random
import os

from config.classes import MATERIAL_MAP, MAX_IMAGES_PER_CLASS

# ============================
# CONFIGURACIÓN
# ============================

ORIGEN = Path("dataset_originales/Warp-C/train_crops")
DESTINO = Path("dataset")

random.seed(42)

# ============================
# BORRAR DATASET ANTERIOR
# ============================

if DESTINO.exists():

    import shutil
    shutil.rmtree(DESTINO)

# ============================
# CREAR ESTRUCTURA
# ============================

for split in ["train", "valid", "test"]:

    for material in MATERIAL_MAP.keys():

        (DESTINO / split / material).mkdir(
            parents=True,
            exist_ok=True
        )

# ============================
# BUSCAR TODAS LAS IMÁGENES
# ============================

estadisticas = {}

for material, subclases in MATERIAL_MAP.items():

    imagenes = []

    for categoria in ORIGEN.iterdir():

        if not categoria.is_dir():
            continue

        for carpeta in categoria.iterdir():

            if not carpeta.is_dir():
                continue

            if carpeta.name not in subclases:
                continue

            for img in carpeta.glob("*"):

                if img.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:

                    imagenes.append(img)

    print(f"{material}: {len(imagenes)} imágenes encontradas")

    random.shuffle(imagenes)

    if len(imagenes) > MAX_IMAGES_PER_CLASS:

        imagenes = imagenes[:MAX_IMAGES_PER_CLASS]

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

    for nombre_split, lista in splits.items():

        for i, imagen in enumerate(lista):

            nombre = f"{material}_{i:05d}{imagen.suffix.lower()}"

            copy2(
                imagen,
                DESTINO / nombre_split / material / nombre
            )

    estadisticas[material] = {

        "total": len(imagenes),
        "train": len(train),
        "valid": len(valid),
        "test": len(test)

    }

# ============================
# RESUMEN
# ============================

print("\n" + "=" * 60)
print("DATASET GENERADO")
print("=" * 60)

for material, datos in estadisticas.items():

    print(
        f"{material:<12}"
        f" Total: {datos['total']:>4}"
        f" | Train: {datos['train']:>4}"
        f" | Valid: {datos['valid']:>4}"
        f" | Test: {datos['test']:>4}"
    )

print("\nProceso terminado correctamente.")