import cv2

camara = cv2.VideoCapture(1)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    exit()

while True:

    ret, frame = camara.read()

    if not ret:
        break

    cv2.imshow("Basurero IA", frame)

    tecla = cv2.waitKey(1)

    if tecla == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()