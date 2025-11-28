import cv2
import face_recognition
import pickle
import numpy as np
import mediapipe as mp

# --- CONFIGURACIÓN ---
# Tolerancia: Cuanto más bajo, más estricto.
# 0.6 = Por defecto (puede confundir personas).
# 0.50 = Muy estricto (ideal para seguridad).
TOLERANCE = 0.50

print("[INFO] Cargando encodings...")
try:
    data = pickle.loads(open("encodings.pickle", "rb").read())
    known_encodings = data["encodings"]
    known_names = data["names"]
except FileNotFoundError:
    print("[ERROR] No se encontró 'encodings.pickle'. Ejecuta encode_faces.py primero.")
    exit()

# --- Inicialización de MediaPipe ---
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

print("[INFO] Iniciando la cámara...")
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convertir a RGB para MediaPipe y face_recognition
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape

    # 1. DETECCIÓN (MediaPipe)
    results = face_detector.process(rgb_frame)
    face_locations_pixel = []

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            # Convertir coordenadas normalizadas a píxeles
            left = int(bbox.xmin * w)
            top = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            # Ajustar límites y formato (top, right, bottom, left)
            top, left = max(0, top), max(0, left)
            bottom, right = min(h, top + height), min(w, left + width)
            face_locations_pixel.append((top, right, bottom, left))

    # 2. CODIFICACIÓN (face_recognition)
    current_face_encodings = face_recognition.face_encodings(rgb_frame, face_locations_pixel)
    face_names = []

    # 3. COMPARACIÓN INTELIGENTE (Mejora A: El Mejor de los Válidos)
    for face_encoding in current_face_encodings:
        name = "Desconocido"

        # Si no tenemos base de datos, saltamos
        if len(known_encodings) > 0:
            # A. Calculamos la DISTANCIA matemática con TODAS las caras conocidas
            # (0.0 = idéntico, 1.0 = muy diferente)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)

            # B. Buscamos el índice de la MENOR distancia (el más parecido)
            best_match_index = np.argmin(face_distances)

            # C. Verificamos si esa "mejor distancia" cumple con nuestra tolerancia estricta
            if face_distances[best_match_index] < TOLERANCE:
                name = known_names[best_match_index]

                # Opcional: Mostrar la confianza en consola para depurar
                # print(f"Detectado: {name} - Distancia: {face_distances[best_match_index]:.2f}")

        face_names.append(name)

    # 4. DIBUJAR RESULTADOS
    for (top, right, bottom, left), name in zip(face_locations_pixel, face_names):
        # Color: Verde si es conocido, Rojo si es desconocido
        color = (0, 255, 0) if name != "Desconocido" else (0, 0, 255)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Fondo para el texto
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)

        # Texto con el nombre
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

    cv2.imshow('Sistema de Seguridad - Reconocimiento Facial', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()