import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
cap = cv2.VideoCapture(0)

box_active = False
pinch_was_active = False

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    if res.multi_hand_landmarks:
        hand_count = len(res.multi_hand_landmarks)
        cv2.putText(frame, f"Hands: {hand_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        for lm in res.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        if hand_count == 2:
            tips = []
            for hand_lm in res.multi_hand_landmarks:
                idx_tip = hand_lm.landmark[8]
                thm_tip = hand_lm.landmark[4]
                h, w = frame.shape[:2]
                tips.append((int(idx_tip.x * w), int(idx_tip.y * h)))
                tips.append((int(thm_tip.x * w), int(thm_tip.y * h)))

            d1 = ((tips[0][0] - tips[1][0])**2 + (tips[0][1] - tips[1][1])**2)**0.5
            d2 = ((tips[2][0] - tips[3][0])**2 + (tips[2][1] - tips[3][1])**2)**0.5

            pinch_now = d1 < 40 and d2 < 40

            # Pinch toggles box state
            if pinch_now and not pinch_was_active:
                box_active = not box_active
            pinch_was_active = pinch_now

            if box_active:
                # Create mask for quadrilateral box (tips[0]-tips[1]-tips[3]-tips[2])
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                pts = np.array([tips[0], tips[1], tips[3], tips[2]], np.int32)
                cv2.fillPoly(mask, [pts], 255)
                
                # Apply blur to the box region
                blurred = cv2.GaussianBlur(frame, (99, 99), 0)
                # Replace only the box region with blurred version
                frame[:] = np.where(mask[..., None], blurred, frame)
                
                # Draw black outline box on top
                cv2.line(frame, tips[0], tips[1], (0, 0, 0), 6)
                cv2.line(frame, tips[1], tips[3], (0, 0, 0), 6)
                cv2.line(frame, tips[3], tips[2], (0, 0, 0), 6)
                cv2.line(frame, tips[2], tips[0], (0, 0, 0), 6)
            else:
                # Normal mode - just draw hand connection lines in green
                if hand_count == 2:
                    cv2.line(frame, tips[0], tips[1], (0, 255, 0), 4)
                    cv2.line(frame, tips[1], tips[3], (0, 255, 0), 4)
                    cv2.line(frame, tips[3], tips[2], (0, 255, 0), 4)
                    cv2.line(frame, tips[2], tips[0], (0, 255, 0), 4)
    else:
        cv2.putText(frame, "Show both hands to camera", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Face Cam + Pinch to Toggle Blur Box", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()