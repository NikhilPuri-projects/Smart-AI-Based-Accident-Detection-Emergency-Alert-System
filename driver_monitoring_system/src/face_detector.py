import cv2
import numpy as np
import time
from mediapipe import Image, ImageFormat
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==============================
# ALERT CONFIG (REPLACED MQTT)
# ==============================
ALERT_COOLDOWN = 10.0
last_alert_time = 0

# ==============================
# MEDIAPIPE FACE LANDMARKER
# ==============================
MODEL_PATH = "models/face_landmarker.task"

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    output_face_blendshapes=True
)
landmarker = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

# ==============================
# LANDMARK INDICES
# ==============================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

POSE_LANDMARKS = {
    "nose": 1,
    "chin": 152,
    "left_eye": 33,
    "right_eye": 263,
    "left_mouth": 61,
    "right_mouth": 291
}

# ==============================
# THRESHOLDS
# ==============================
EAR_THRESHOLD = 0.20
DROWSY_TIME = 3.0
UNCONSCIOUS_TIME = 7.0
DISTRACTED_TIME = 4.0
FACE_LOST_TIME = 2.0

PAIN_SCORE_THRESHOLD = 1.2
PAIN_CONFIRM_TIME = 2.0

# ==============================
# TIMERS
# ==============================
eye_closed_start = None
head_off_start = None
face_missing_start = None
pain_start = None


def eye_aspect_ratio(landmarks, indices, w, h):
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]
    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    hdist = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return (v1 + v2) / (2.0 * hdist)


def estimate_head_pose(landmarks, w, h):
    image_points = np.array([
        (landmarks[POSE_LANDMARKS["nose"]].x * w, landmarks[POSE_LANDMARKS["nose"]].y * h),
        (landmarks[POSE_LANDMARKS["chin"]].x * w, landmarks[POSE_LANDMARKS["chin"]].y * h),
        (landmarks[POSE_LANDMARKS["left_eye"]].x * w, landmarks[POSE_LANDMARKS["left_eye"]].y * h),
        (landmarks[POSE_LANDMARKS["right_eye"]].x * w, landmarks[POSE_LANDMARKS["right_eye"]].y * h),
        (landmarks[POSE_LANDMARKS["left_mouth"]].x * w, landmarks[POSE_LANDMARKS["left_mouth"]].y * h),
        (landmarks[POSE_LANDMARKS["right_mouth"]].x * w, landmarks[POSE_LANDMARKS["right_mouth"]].y * h),
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1),
    ])

    focal_length = w
    center = (w / 2, h / 2)

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4, 1))

    success, rvec, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )

    if not success:
        return None, None

    rot_matrix, _ = cv2.Rodrigues(rvec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_matrix)
    pitch, yaw, roll = angles
    return pitch, yaw


def compute_pain_score(blendshapes):
    pain_keys = [
        "browDownLeft", "browDownRight",
        "eyeSquintLeft", "eyeSquintRight",
        "jawOpen",
        "mouthStretchLeft", "mouthStretchRight",
        "mouthFrownLeft", "mouthFrownRight"
    ]
    score = 0.0
    for b in blendshapes:
        if b.category_name in pain_keys:
            score += b.score
    return score


while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.time()
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    driver_state = "NORMAL"
    eye_state = "N/A"
    head_state = "N/A"
    face_state = "FACE LOST"
    expression_state = "NORMAL"
    pain_confirmed = False

    if result.face_landmarks:
        face_state = "FACE DETECTED"
        face_missing_start = None
        landmarks = result.face_landmarks[0]

        ear = (
            eye_aspect_ratio(landmarks, LEFT_EYE, w, h) +
            eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
        ) / 2.0

        if ear < EAR_THRESHOLD:
            if eye_closed_start is None:
                eye_closed_start = now
            eye_state = "CLOSED"
        else:
            eye_closed_start = None
            eye_state = "OPEN"

        pitch, yaw = estimate_head_pose(landmarks, w, h)

        if pitch is not None:
            if yaw > 15:
                head_state = "RIGHT"
            elif yaw < -15:
                head_state = "LEFT"
            elif pitch < -15:
                head_state = "DOWN"
            else:
                head_state = "FORWARD"

            if head_state in ["LEFT", "RIGHT", "DOWN"]:
                if head_off_start is None:
                    head_off_start = now
            else:
                head_off_start = None

        if result.face_blendshapes:
            pain_score = compute_pain_score(result.face_blendshapes[0])

            if pain_score > PAIN_SCORE_THRESHOLD:
                expression_state = "PAIN"
                if pain_start is None:
                    pain_start = now
                elif now - pain_start >= PAIN_CONFIRM_TIME:
                    pain_confirmed = True
            else:
                expression_state = "NORMAL"
                pain_start = None

    else:
        if face_missing_start is None:
            face_missing_start = now

    if face_missing_start and (now - face_missing_start) >= FACE_LOST_TIME:
        driver_state = "FACE_LOST"

    elif eye_closed_start:
        closed_duration = now - eye_closed_start
        if closed_duration >= UNCONSCIOUS_TIME:
            driver_state = "UNCONSCIOUS"
        elif closed_duration >= DROWSY_TIME:
            driver_state = "DROWSY"

    elif head_off_start and (now - head_off_start) >= DISTRACTED_TIME:
        driver_state = "DISTRACTED"

    else:
        driver_state = "NORMAL"

    # ✅ ALERT (REPLACES MQTT, SAME LOGIC)
    if pain_confirmed:
        if time.time() - last_alert_time > ALERT_COOLDOWN:
            print("🚨 MEDICAL ALERT:", {
                "driver_state": driver_state,
                "expression": expression_state,
                "timestamp": int(time.time())
            })
            last_alert_time = time.time()

    # ✅ ALL UI KEPT SAME
    cv2.putText(frame, f"Driver State: {driver_state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Face: {face_state}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"Eyes: {eye_state}", (20, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"Head: {head_state}", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"Expression: {expression_state}", (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255) if expression_state == "PAIN" else (0, 255, 0), 2)
    cv2.putText(frame, f"Pain Confirmed: {'YES' if pain_confirmed else 'NO'}",
                (20, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 0, 255) if pain_confirmed else (0, 255, 0), 2)

    cv2.imshow("Driver Monitoring – State Engine", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()