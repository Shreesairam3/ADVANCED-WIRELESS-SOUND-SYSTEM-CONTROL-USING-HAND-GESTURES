import cv2
import mediapipe as mp
import pyautogui
import time
import math

# ------------------ BASIC INFO ------------------
print("OpenCV:", cv2.__version__)
print("Screen:", pyautogui.size())

MODEL_PATH = "models/hand_landmarker.task"

# ------------------ MEDIAPIPE SETUP ------------------
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

# ------------------ CAMERA ------------------
cap = cv2.VideoCapture(0)

# ------------------ HELPERS ------------------
def dist(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])

last_action_time = 0
ACTION_DELAY = 1.0
gesture_text = "No Gesture"

# ------------------ MAIN LOOP ------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int(time.time() * 1000)
    result = detector.detect_for_video(mp_image, timestamp)

    now = time.time()

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]

        thumb  = (int(lm[4].x * w),  int(lm[4].y * h))
        index  = (int(lm[8].x * w),  int(lm[8].y * h))
        middle = (int(lm[12].x * w), int(lm[12].y * h))
        pinky  = (int(lm[20].x * w), int(lm[20].y * h))

        # Draw landmarks
        for p in [thumb, index, middle, pinky]:
            cv2.circle(frame, p, 8, (0, 255, 0), -1)

        if now - last_action_time > ACTION_DELAY:

            # Volume Up
            if dist(thumb, index) > 90:
                pyautogui.press("volumeup")
                gesture_text = "Volume Up"
                last_action_time = now

            # Volume Down
            elif dist(thumb, index) < 40:
                pyautogui.press("volumedown")
                gesture_text = "Volume Down"
                last_action_time = now

            # Play / Pause
            elif dist(index, middle) < 30:
                pyautogui.press("playpause")
                gesture_text = "Play / Pause"
                last_action_time = now

            # Next Track (Swipe Right)
            elif index[0] - thumb[0] > 150:
                pyautogui.press("nexttrack")
                gesture_text = "Next Track"
                last_action_time = now

            # Previous Track (Swipe Left)
            elif thumb[0] - index[0] > 150:
                pyautogui.press("prevtrack")
                gesture_text = "Previous Track"
                last_action_time = now

            # Mute
            elif dist(index, pinky) > 120:
                pyautogui.press("volumemute")
                gesture_text = "Mute"
                last_action_time = now

    # ------------------ UI OVERLAY ------------------
    cv2.rectangle(frame, (0, 0), (400, 60), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"Gesture: {gesture_text}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.imshow("Hand Gesture Music Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
