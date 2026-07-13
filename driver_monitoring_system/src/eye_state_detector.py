import time

class DriverStateManager:
    def __init__(self,
                 drowsy_threshold=3,
                 unconscious_threshold=7,
                 face_missing_threshold=4):

        self.drowsy_threshold = drowsy_threshold
        self.unconscious_threshold = unconscious_threshold
        self.face_missing_threshold = face_missing_threshold

        self.last_eye_state = "OPEN"
        self.eye_closed_start = None
        self.last_face_seen_time = time.time()

    def update(self, eye_state_detected, face_detected):
        now = time.time()

        if face_detected:
            self.last_face_seen_time = now

        face_missing_duration = now - self.last_face_seen_time

        if eye_state_detected in ["OPEN", "CLOSED"]:
            self.last_eye_state = eye_state_detected
            if eye_state_detected == "CLOSED":
                if self.eye_closed_start is None:
                    self.eye_closed_start = now
            else:
                self.eye_closed_start = None

        closed_duration = (
            now - self.eye_closed_start
            if self.eye_closed_start else 0
        )

        if face_missing_duration >= self.face_missing_threshold:
            return "UNCONSCIOUS"

        if closed_duration >= self.unconscious_threshold:
            return "UNCONSCIOUS"

        if closed_duration >= self.drowsy_threshold:
            return "DROWSY"

        return "NORMAL"
