import cv2

FACE_CASCADE = "utils/haar/haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(FACE_CASCADE)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        eye_y1 = y + int(h * 0.15)
        eye_y2 = y + int(h * 0.55)
        eye_x1 = x + int(w * 0.15)
        eye_x2 = x + int(w * 0.85)

        cv2.rectangle(
            frame,
            (eye_x1, eye_y1),
            (eye_x2, eye_y2),
            (255,0,0),
            2
        )

    cv2.imshow("Face + Eye Region Test", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
