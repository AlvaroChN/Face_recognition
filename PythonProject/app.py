from flask import Flask, render_template, Response
import cv2
import face_recognition
import pickle
import numpy as np
import mediapipe as mp

app = Flask(__name__)

# --- CARGA DE RECURSOS (Igual que antes) ---
print("[INFO] Cargando encodings y modelos...")
data = pickle.loads(open("encodings.pickle", "rb").read())
known_encodings = data["encodings"]
known_names = data["names"]

mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)


# --- FUNCIÓN GENERADORA (La magia del streaming) ---
def generate_frames():
    video_capture = cv2.VideoCapture(0)  # Abre la cámara

    while True:
        success, frame = video_capture.read()
        if not success:
            break

        # 1. Convertir y Procesar (Igual que tu script original)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        results = face_detector.process(rgb_frame)

        face_locations_pixel = []

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                left = int(bbox.xmin * w)
                top = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                top, left = max(0, top), max(0, left)
                bottom, right = min(h, top + height), min(w, left + width)
                face_locations_pixel.append((top, right, bottom, left))

        # 2. Reconocimiento
        current_face_encodings = face_recognition.face_encodings(rgb_frame, face_locations_pixel)
        face_names = []

        for face_encoding in current_face_encodings:
            TOLERANCE = 0.55
            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=TOLERANCE)
            name = "Desconocido"

            if True in matches:
                first_match_index = matches.index(True)
                name = known_names[first_match_index]

            face_names.append(name)

        # 3. Dibujar en el Frame
        for (top, right, bottom, left), name in zip(face_locations_pixel, face_names):
            color = (0, 255, 0) if name != "Desconocido" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

        # 4. ENVIAR EL FRAME A LA WEB
        # Convertimos la imagen de vuelta a bytes para enviarla por internet
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        # Esta sintaxis extraña es necesaria para el streaming MJPEG
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# --- RUTAS DE LA PÁGINA WEB ---
@app.route('/')
def index():
    # Muestra la página HTML (Frontend)
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    # Ruta secreta que alimenta la imagen <img src="..."> del HTML
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    # Inicia el servidor web
    app.run(debug=True)