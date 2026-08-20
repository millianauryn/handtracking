import os
import cv2
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

base = python.BaseOptions(model_asset_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"))
opts = vision.HandLandmarkerOptions(
    base_options=base,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
)
landmarker = vision.HandLandmarker.create_from_options(opts)

cap = cv2.VideoCapture(0)
ts = 0
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    ts += 1
    frame = cv2.flip(frame, 1)
    result = landmarker.detect_for_video(
        Image(image_format=ImageFormat.SRGB, data=frame),
        ts,
    )
    for hand in result.hand_landmarks:
        for lm in hand:
            x, y = int(lm.x * frame.shape[1]), int(lm.y * frame.shape[0])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)

    cv2.imshow("Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
try:
    landmarker.close()
except TypeError:
    pass