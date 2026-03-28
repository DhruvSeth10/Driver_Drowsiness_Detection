import os
import cv2
import numpy as np
import time
import pyttsx3
import mediapipe as mp
import threading
import winsound

# -------------------- INIT --------------------
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
print("[INFO] Starting Drowsiness Detection System...")

# -------------------- VOICE (NON-BLOCKING) --------------------
engine = pyttsx3.init()

def speak(text):
    def run():
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=run, daemon=True).start()

# -------------------- THRESHOLDS --------------------
EAR_THRESHOLD = 0.22
YAWN_THRESHOLD = 20
EAR_CONSEC_FRAMES = 20
ALERT_COOLDOWN = 3

# -------------------- STATE --------------------
ear_counter = 0
sleep_alerted = False
yawn_alerted = False
last_alert_time = 0

# -------------------- LOGGING --------------------
def log_event(event):
    with open("drowsiness_log.txt", "a") as f:
        f.write(f"{event} at {time.ctime()}\n")

# -------------------- MEDIAPIPE --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5
)

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
TOP_LIP = [13]
BOTTOM_LIP = [14]

# -------------------- FUNCTIONS --------------------
def calculate_EAR(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def lip_distance(top, bottom):
    return abs(top[0][1] - bottom[0][1])

def play_alarm():
    def beep():
        for _ in range(2):
            winsound.Beep(1000, 300)
            time.sleep(0.1)
    threading.Thread(target=beep, daemon=True).start()

# -------------------- VIDEO --------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERROR] Cannot open webcam")
    exit()

print("[INFO] Webcam started")

# -------------------- PERFORMANCE --------------------
frame_count = 0

# -------------------- LOOP --------------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Frame not captured")
        break

    frame_count += 1
    if frame_count % 2 != 0:  # Skip alternate frames
        continue

    frame = cv2.resize(frame, (640, 480))
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        face_landmarks = result.multi_face_landmarks[0]
        landmarks = face_landmarks.landmark

        left_eye = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in LEFT_EYE])
        right_eye = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in RIGHT_EYE])

        left_ear = calculate_EAR(left_eye)
        right_ear = calculate_EAR(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0

        top_lip = [(landmarks[i].x * w, landmarks[i].y * h) for i in TOP_LIP]
        bottom_lip = [(landmarks[i].x * w, landmarks[i].y * h) for i in BOTTOM_LIP]

        face_height = abs((landmarks[10].y - landmarks[152].y) * h)
        mouth_open = (lip_distance(top_lip, bottom_lip) / face_height) * 100

        # -------------------- DRAW --------------------
        cv2.polylines(frame, [np.int32(left_eye)], True, (0, 255, 0), 1)
        cv2.polylines(frame, [np.int32(right_eye)], True, (0, 255, 0), 1)

        for point in top_lip + bottom_lip:
            cv2.circle(frame, (int(point[0]), int(point[1])), 2, (0, 255, 0), -1)

        cv2.putText(frame, f"EAR: {avg_ear:.2f}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"YAWN: {mouth_open:.2f}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        current_time = time.time()

        # -------------------- SLEEP DETECTION --------------------
        if avg_ear < EAR_THRESHOLD:
            ear_counter += 1
            if ear_counter >= EAR_CONSEC_FRAMES:
                if not sleep_alerted and (current_time - last_alert_time > ALERT_COOLDOWN):
                    play_alarm()
                    speak("Wake up! You are feeling sleepy")
                    log_event("Sleep detected")

                    sleep_alerted = True
                    last_alert_time = current_time

                cv2.putText(frame, "SLEEP ALERT!", (20, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            ear_counter = 0
            sleep_alerted = False

        # -------------------- YAWN DETECTION --------------------
        if mouth_open > YAWN_THRESHOLD:
            if not yawn_alerted and (current_time - last_alert_time > ALERT_COOLDOWN):
                speak("You are yawning")
                log_event("Yawn detected")

                yawn_alerted = True
                last_alert_time = current_time

            cv2.putText(frame, "YAWNING!", (20, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
        else:
            yawn_alerted = False

    else:
        cv2.putText(frame, "No face detected", (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Drowsiness Detector", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        print("[INFO] Exiting...")
        break

# -------------------- CLEANUP --------------------
cap.release()
cv2.destroyAllWindows()
face_mesh.close()


# Setup to run the project:
# py -3.10 -m venv venv && venv\Scripts\activate && pip install numpy==1.24.4 mediapipe==0.10.9 opencv-python pyttsx3