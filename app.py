import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

from Funciones.condicionales import condicionalesLetras
from Funciones.normalizacionCords import obtenerAngulos

lectura_actual = 0

# ======== NUEVO SISTEMA: HAND LANDMARKER ========
# Modelo recomendado por MediaPipe
MODEL_PATH = "hand_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

detector = HandLandmarker.create_from_options(options)

# ======== INICIAR CÁMARA ========
cap = cv2.VideoCapture(0)
wCam, hCam = 1280, 720
cap.set(3, wCam)
cap.set(4, hCam)

frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    # Convertir a formato MediaPipe
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # ======== PROCESAR FRAME ========
    results = detector.detect_for_video(mp_image, frame_id)
    frame_id += 1

    if results.hand_landmarks:
        # SOLO PARA COMPATIBILIDAD CON TU CÓDIGO EXISTENTE:
        class FakeResults:
            pass

        class FakeHandLandmarks:
            def __init__(self, landmarks):
                self.landmark = []
                for lm in landmarks:
                    p = type("obj", (object,), {"x": lm.x, "y": lm.y, "z": lm.z})
                    self.landmark.append(p)

        fake = FakeResults()
        fake.multi_hand_landmarks = [FakeHandLandmarks(hand) for hand in results.hand_landmarks]

        # ===== TU LÓGICA ORIGINAL =====
        angulosid = obtenerAngulos(fake, width, height)[0]

        dedos = []
        if angulosid[5] > 125:
            dedos.append(1)
        else:
            dedos.append(0)

        if angulosid[4] > 150:
            dedos.append(1)
        else:
            dedos.append(0)

        for id in range(0, 4):
            if angulosid[id] > 90:
                dedos.append(1)
            else:
                dedos.append(0)

        TotalDedos = dedos.count(1)
        condicionalesLetras(dedos, frame)

        pinky = obtenerAngulos(fake, width, height)[1]
        pinkY = pinky[1] + pinky[0]
        resta = pinkY - lectura_actual
        lectura_actual = pinkY
        print(abs(resta), pinkY, lectura_actual)

        # Letra J con movimiento
        if dedos == [0, 0, 1, 0, 0, 0]:
            if abs(resta) > 30:
                print("J en movimiento")
                cv2.rectangle(frame, (0, 0), (100, 100), (255, 255, 255), -1)
                cv2.putText(frame, 'J', (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 2)

        # ===== DIBUJAR LANDMARKS =====
        for hand in results.hand_landmarks:
            for lm in hand:
                cx, cy = int(lm.x * width), int(lm.y * height)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

    cv2.imshow("Frame", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
