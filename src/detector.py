import cv2
from ultralytics import YOLO

# Cargar el modelo preentrenado
modelo = YOLO("yolo11n.pt")

# Abrir la cámara (cambia el índice si es necesario)
camara = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

print("Presiona 'q' para salir.")

while True:

    ret, frame = camara.read()

    if not ret:
        break

    # Ejecutar YOLO sobre el frame
    resultados = modelo(frame)

    # Dibujar las detecciones
    imagen = resultados[0].plot()

    cv2.imshow("Basurero IA", imagen)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()