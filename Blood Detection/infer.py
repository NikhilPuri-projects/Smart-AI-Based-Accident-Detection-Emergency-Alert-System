python infer.pyimport cv2
import torch
import torch.nn as nn

from torchvision import transforms
from torchvision.models import mobilenet_v3_large
from PIL import Image

# Device
device = torch.device("cpu")

# Load Model
model = mobilenet_v3_large(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    2
)

model.load_state_dict(
    torch.load(
        "blood_mobilenetv3.pth",
        map_location=device
    )
)

model.eval()

# IMPORTANT:
# Adjust according to dataset.class_to_idx
classes = ["Blood", "No Blood"]

# Image Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Face Detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Camera
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(100, 100)
    )

    for (x, y, w, h) in faces:

        face_roi = frame[y:y+h, x:x+w]

        rgb = cv2.cvtColor(
            face_roi,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)

        image = transform(image)

        image = image.unsqueeze(0)

        with torch.no_grad():

            output = model(image)

            probs = torch.softmax(
                output,
                dim=1
            )

            confidence, pred = torch.max(
                probs,
                1
            )

        label = classes[pred.item()]
        conf = confidence.item() * 100

        text = f"{label}: {conf:.2f}%"

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            text,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "Blood Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()