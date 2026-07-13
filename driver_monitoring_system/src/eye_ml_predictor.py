import cv2
import joblib
from skimage.feature import hog

IMG_SIZE = 48
ORIENTATIONS = 9
PIXELS_PER_CELL = (12, 12)
CELLS_PER_BLOCK = (2, 2)

class EyeMLPredictor:
    def __init__(self):
        self.model = joblib.load("models/eye_ml_model.pkl")
        self.scaler = joblib.load("models/eye_ml_scaler.pkl")

    def predict(self, eye_img):
        gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

        features = hog(
            gray,
            orientations=ORIENTATIONS,
            pixels_per_cell=PIXELS_PER_CELL,
            cells_per_block=CELLS_PER_BLOCK,
            block_norm="L2-Hys",
            feature_vector=True
        )

        features = self.scaler.transform([features])
        pred = self.model.predict(features)[0]

        return "OPEN" if pred == 1 else "CLOSED"
