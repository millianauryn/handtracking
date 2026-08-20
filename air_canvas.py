import os
import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
))

# indeks landmark: 8=telunjuk 12=jari tengah 4=ibu jari 0=pergelangan
TIP = 8
MID = 12
THUMB = 4
WRIST = 0

EFFECTS = ["\u2764", "\u270c", "\U0001F44D", "\U0001F3A8"]  # stiker yang dipicu gesture

COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (0, 255, 255)]

def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

def count_up(hand, tip_indices):
    n = 0
    for i in tip_indices:
        p = hand[i]
        w = hand[WRIST]
        if p[1] < w[1] - 15:
            n += 1
    return n

def draw_text(frame, text, pos, scale=2.0):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 255), 5)

canvas = None
prev_tip = None
mode = "draw"  # draw | emoji
color_idx = 0
effects = []

cap = cv2.VideoCapture(0)
ts = 0
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    ts += 1
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    result = landmarker.detect_for_video(
        Image(image_format=ImageFormat.SRGB, data=frame), ts)

    if result.hand_landmarks:
        hand = [(int(lm.x * w), int(lm.y * h)) for lm in result.hand_landmarks[0]]
        up = count_up(hand, [8, 12, 16, 20])
        tip = hand[TIP]
        pinch = dist(hand[THUMB], hand[TIP]) < 35

        if mode == "draw":
            if up >= 3:  # tangan buka -> menggambar
                if prev_tip:
                    cv2.line(canvas, prev_tip, tip, COLORS[color_idx], 6)
                prev_tip = tip
            else:
                prev_tip = None
            if up <= 1 and not pinch:  # genggam -> hapus semua
                canvas[:] = 0
                effects.clear()
            if pinch:  # pinch -> ganti warna
                color_idx = (color_idx + 1) % len(COLORS)
        elif mode == "emoji":
            if pinch:  # pinch -> tempel stiker
                effects.append((tip, EFFECTS[color_idx % len(EFFECTS)]))
            if up >= 3:  # buka lagi -> kembali menggambar
                mode = "draw"

        if up == 2:  # dua jari (peace) -> mode emoji
            mode = "emoji"
        if up == 4:  # empat jari -> hapus kanvas
            canvas[:] = 0
            effects.clear()

        # status bar
        status = f"{mode} | {len(effects)} stickers | color {color_idx}"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # render kanvas + stiker
    for pos, e in effects:
        draw_text(canvas, e, (pos[0] - 40, pos[1] - 40), scale=3.0)
    frame = cv2.addWeighted(frame, 1.0, canvas, 1.0, 0)

    cv2.imshow("Air Canvas - reverse engineered", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
try:
    landmarker.close()
except TypeError:
    pass