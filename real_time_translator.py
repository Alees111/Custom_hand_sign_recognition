import cv2
import mediapipe as mp
import numpy as np
import pickle
import pyttsx3
from collections import deque
import threading

# -------------------------------
# Load trained model
# -------------------------------
with open("hand_sign_model.pkl", "rb") as f:
    model = pickle.load(f)

# -------------------------------
# Initialize MediaPipe Hands
# -------------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# -------------------------------
# Initialize Text-to-Speech
# -------------------------------
engine = pyttsx3.init()

# Function to speak asynchronously
def speak(word):
    engine.say(word)
    engine.runAndWait()

# -------------------------------
# Prediction smoothing
# -------------------------------
pred_queue = deque(maxlen=5)
last_spoken = ""

# -------------------------------
# Start webcam
# -------------------------------
cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        continue

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            # Normalize landmarks
            base_x, base_y = handLms.landmark[0].x, handLms.landmark[0].y
            data = []
            for lm in handLms.landmark:
                data.append(lm.x - base_x)
                data.append(lm.y - base_y)

            data = np.array(data).reshape(1, -1)
            prediction = model.predict(data)[0]

            pred_queue.append(prediction)

            if len(pred_queue) == pred_queue.maxlen:
                final_pred = max(set(pred_queue), key=pred_queue.count)

                # Display text
                cv2.putText(img, final_pred, (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0, 255, 0), 2)

                # Speak in separate thread if prediction changed
                if final_pred != last_spoken:
                    threading.Thread(target=speak, args=(final_pred,)).start()
                    last_spoken = final_pred

    cv2.imshow("Hand Sign Translator", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
