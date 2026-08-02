from ultralytics import YOLO

# Cargar el modelo preentrenado
modelo = YOLO("yolo11n.pt")

# Ejecutar la detección
resultados = modelo("assets/test_images/botella.jpg")

# Obtener el primer resultado
resultado = resultados[0]

# Mostrar información básica
print(resultado)

# Mostrar la imagen con las detecciones
resultado.show()

# Guardar la imagen con los cuadros dibujados
resultado.save(filename="assets/results/resultado.jpg")