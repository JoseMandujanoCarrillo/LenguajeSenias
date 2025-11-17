import cv2
import mediapipe as mp
from Funciones.condicionales import condicionalesLetras
from Funciones.normalizacionCords import obtenerAngulos

lectura_actual = 0

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
mp_drawing_styles = mp.solutions.drawing_styles

cap = cv2.VideoCapture(0)
wCam, hCam = 1280, 720
cap.set(3, wCam)
cap.set(4, hCam)

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.75
) as hands:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        height, width, _ = frame.shape
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:

            # Obtener TODOS los valores solo 1 vez
            angulosid, pinky = obtenerAngulos(results, width, height)

            # --- DETECCIÓN DE DEDOS ---
            dedos = []

            # Pulgar externo
            dedos.append(1 if angulosid[5] > 125 else 0)
            # Pulgar interno
            dedos.append(1 if angulosid[4] > 150 else 0)

            # Índice, medio, anular, meñique
            for i in range(4):
                dedos.append(1 if angulosid[i] > 90 else 0)

            # -----------------------------
            #     LETRA I (posición)
            # -----------------------------
            letra_I = [0, 0, 0, 0, 0, 1]  # correcto

            es_I = (dedos == letra_I)

            # -----------------------------
            #     MOVIMIENTO J
            # -----------------------------
            pinky_x = pinky[0]  # posición X del meñique

            movimiento = pinky_x - lectura_actual
            lectura_actual = pinky_x

            es_J = es_I and abs(movimiento) > 0.03  # depende de tu cámara

            if es_J:
                cv2.rectangle(frame, (0, 0), (100, 100), (255, 255, 255), -1)
                cv2.putText(frame, "J", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 3, (0,0,0), 2)
                print("J")

            elif es_I:
                cv2.rectangle(frame, (0, 0), (100, 100), (255, 255, 255), -1)
                cv2.putText(frame, "I", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 3, (0,0,0), 2)
                print("I")

            # --- Dibujar mano ---
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

        cv2.imshow("Frame", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
