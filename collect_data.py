import cv2
import mediapipe as mp
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

label = input("Enter label (Hello, Yes, No, Thanks, Love, Please, Excellent, Sir Hamza the Great): ")
save_path = f"dataset/{label}"
os.makedirs(save_path, exist_ok=True)

count = 0

while True:
    success, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            data = []
            for lm in handLms.landmark:
                data.append(lm.x)
                data.append(lm.y)

            with open(f"{save_path}/{count}.txt", "w") as f:
                f.write(",".join(map(str, data)))

            count += 1
            print("Saved", count)

    cv2.imshow("Collecting Data", img)

    if cv2.waitKey(1) & 0xFF == 27 or count == 200:
        break

cap.release()
cv2.destroyAllWindows()
