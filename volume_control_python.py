# import cv2
# import mediapipe as mp
# import pyautogui
# import os
#
# x1=y1=x2=y2=0
#
#
#
# webcam=cv2.VideoCapture(0) # 0 means 1 webcam
# my_hands = mp.solutions.hands.Hands()
# drawling_utils=mp.solutions.drawing_utils
#
#
#
#
# while True:
#     _,image = webcam.read()
#     image=cv2.flip(image,1)
#     frame_height ,  frame_width, _= image.shape
#     rgb_image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
#     output=my_hands.process(rgb_image)
#     hands= output.multi_hand_landmarks
#     if hands:
#         for hand in hands:
#             drawling_utils.draw_landmarks(image,hand)
#             landmarks= hand.landmark
#             for id,landmark in enumerate(landmarks):
#                 x=int(landmark.x  * frame_width)
#                 y=int(landmark.y  * frame_height)
#                 if id == 8 :
#                     cv2.circle(img=image,center=(x,y),radius=8,color=(0,255,255),thickness=3)
#                     x1=x
#                     y1=y
#                 if id == 4 :
#                     cv2.circle(img=image,center=(x,y),radius=8,color=(0,0,255),thickness=3)
#                     x2=x
#                     y2=y
#         dist= ((x2-x1) ** 2 + (y2-y1)**2) ** (0.5) // 4
#         cv2.line(image,(x1,y1),(x2,y2),(0,255,0),5)
#         # if dist > 50 :
#         #     pyautogui.press("volumeup")
#         # else:
#         #     pyautogui.press("volumedown")
#         if dist > 50:
#             os.system("osascript -e 'set volume output volume (output volume of (get volume settings) + 5)'")
#         else:
#             os.system("osascript -e 'set volume output volume (output volume of (get volume settings) - 5)'")
#     cv2.imshow("Hand Volume Control for Odigo", image)
#     if cv2.waitKey(10)==ord("B"):
#         break
# webcam.release()
# cv2.destroyAllWindows()
"""
Hand Gesture Volume Controller
- Pinch (index + thumb distance) → Volume up / down
- Press Q to quit
"""

import cv2
import mediapipe as mp
import numpy as np
import os
from collections import deque

webcam = cv2.VideoCapture(0)
webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

hands_detector = mp.solutions.hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
    model_complexity=0          # fastest model
)
draw_utils = mp.solutions.drawing_utils

vol_history  = deque(maxlen=5)
last_vol     = -1               # only call osascript when volume actually changes
FONT         = cv2.FONT_HERSHEY_SIMPLEX


def set_volume(vol):
    vol = max(0, min(100, int(vol)))
    if vol != last_vol:
        os.system(f"osascript -e 'set volume output volume {vol}'")
        return vol
    return last_vol


while True:
    ret, frame = webcam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    fh, fw = frame.shape[:2]

    # Resize before processing to speed up MediaPipe
    small  = cv2.resize(frame, (320, 240))
    rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    result = hands_detector.process(rgb)

    volume = int(np.mean(vol_history)) if vol_history else 50

    if result.multi_hand_landmarks:
        hand_lm = result.multi_hand_landmarks[0]

        # Scale landmarks back to full frame size
        lm = hand_lm.landmark
        x1 = int(lm[8].x * fw);  y1 = int(lm[8].y * fh)   # index tip
        x2 = int(lm[4].x * fw);  y2 = int(lm[4].y * fh)   # thumb tip

        dist   = ((x2-x1)**2 + (y2-y1)**2) ** 0.5
        mapped = float(np.interp(dist, [20, 220], [0, 100]))
        vol_history.append(mapped)
        volume   = int(np.mean(vol_history))
        last_vol = set_volume(volume)

        # Draw
        cv2.circle(frame, (x1, y1), 10, (0, 220, 255), -1)
        cv2.circle(frame, (x2, y2), 10, (0, 165, 255), -1)
        cv2.line(frame, (x1, y1), (x2, y2), (80, 220, 80), 2)

        draw_utils.draw_landmarks(frame, hand_lm, mp.solutions.hands.HAND_CONNECTIONS)

    # HUD
    cv2.rectangle(frame, (0, 0), (fw, 40), (15, 15, 15), -1)
    cv2.putText(frame, f"VOL: {volume}%", (12, 28), FONT, 0.8, (0, 220, 255), 2)

    # Volume bar
    bx, by, bw, bh = fw-35, 50, 18, fh-100
    cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (40, 40, 40), -1)
    filled = int(bh * volume / 100)
    color  = (80, 220, 80) if volume < 60 else (0, 165, 255) if volume < 85 else (60, 60, 220)
    if filled > 0:
        cv2.rectangle(frame, (bx+2, by+bh-filled), (bx+bw-2, by+bh), color, -1)

    cv2.imshow("Volume Controller", frame)
    if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q')):
        break

webcam.release()
cv2.destroyAllWindows()