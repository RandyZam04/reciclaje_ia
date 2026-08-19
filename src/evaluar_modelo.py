from ultralytics import YOLO
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =========================================================
# CONFIGURACIÓN
# =========================================================

MODELO = Path(
    "runs/classify/runs/classify/"
    "basureroIA_V2/weights/best.pt"
)

DATASET_TEST = Path("dataset/test")

IMG_SIZE = 640


# =========================================================
# CARGAR MODELO
# =========================================================

print("=" * 60)
print("EVALUACIÓN FINAL DEL MODELO")
print("=" * 60)

modelo = YOLO(MODELO)

print(f"\nModelo cargado desde:\n{MODELO}")


# =========================================================
# OBTENER CLASES
# =========================================================

nombres_clases = modelo.names

print("\nClases del modelo:")

for indice, nombre in nombres_clases.items():
    print(f"{indice}: {nombre}")


# =========================================================
# PREPARAR DATOS
# =========================================================

y_true = []
y_pred = []
confianzas = []

extensiones = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# =========================================================
# RECORRER TEST
# =========================================================

for indice_clase, nombre_clase in nombres_clases.items():

    carpeta = DATASET_TEST / nombre_clase

    imagenes = [
        archivo
        for archivo in carpeta.rglob("*")
        if archivo.is_file()
        and archivo.suffix.lower() in extensiones
    ]

    print(
        f"\nEvaluando {nombre_clase}: "
        f"{len(imagenes)} imágenes"
    )

    resultados = modelo.predict(
        source=[str(img) for img in imagenes],
        imgsz=IMG_SIZE,
        verbose=False
    )

    for resultado in resultados:

        prediccion = resultado.probs.top1
        confianza = resultado.probs.top1conf.item()

        y_true.append(indice_clase)
        y_pred.append(prediccion)
        confianzas.append(confianza)


# =========================================================
# CONVERTIR A NUMPY
# =========================================================

y_true = np.array(y_true)
y_pred = np.array(y_pred)
confianzas = np.array(confianzas)


# =========================================================
# MÉTRICAS GENERALES
# =========================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision_macro = precision_score(
    y_true,
    y_pred,
    average="macro"
)

recall_macro = recall_score(
    y_true,
    y_pred,
    average="macro"
)

f1_macro = f1_score(
    y_true,
    y_pred,
    average="macro"
)


print("\n" + "=" * 60)
print("MÉTRICAS GENERALES")
print("=" * 60)

print(f"Accuracy:        {accuracy:.4f} ({accuracy:.2%})")
print(f"Precision Macro: {precision_macro:.4f}")
print(f"Recall Macro:    {recall_macro:.4f}")
print(f"F1 Macro:        {f1_macro:.4f}")


# =========================================================
# REPORTE POR CLASE
# =========================================================

lista_nombres = [
    nombres_clases[i]
    for i in range(len(nombres_clases))
]

print("\n" + "=" * 60)
print("MÉTRICAS POR CLASE")
print("=" * 60)

print(
    classification_report(
        y_true,
        y_pred,
        target_names=lista_nombres,
        digits=4
    )
)


# =========================================================
# ERRORES
# =========================================================

correctas = np.sum(
    y_true == y_pred
)

incorrectas = np.sum(
    y_true != y_pred
)

print("=" * 60)
print("PREDICCIONES")
print("=" * 60)

print(f"Total evaluadas: {len(y_true)}")
print(f"Correctas:       {correctas}")
print(f"Incorrectas:     {incorrectas}")

print(
    f"Confianza media: "
    f"{np.mean(confianzas):.2%}"
)


# =========================================================
# MATRIZ DE CONFUSIÓN
# =========================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=lista_nombres
)

fig, ax = plt.subplots(
    figsize=(9, 9)
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title(
    "Matriz de Confusión - BasureroIA V2"
)

plt.xticks(rotation=45)

plt.tight_layout()

SALIDA = (
    "runs/classify/runs/classify/"
    "basureroIA_V2/"
    "confusion_matrix_test.png"
)

plt.savefig(
    SALIDA,
    dpi=200
)

plt.show()

print(
    f"\nMatriz guardada en:\n{SALIDA}"
)