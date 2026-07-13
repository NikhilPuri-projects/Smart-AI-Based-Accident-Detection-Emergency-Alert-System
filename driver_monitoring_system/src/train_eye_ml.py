import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib
from tqdm import tqdm

# ================= CONFIG =================
DATASET_DIR = "datasets/eyes"
IMG_SIZE = 48

# THESE VALUES DEFINE FEATURE COUNT = 324
ORIENTATIONS = 9
PIXELS_PER_CELL = (12, 12)
CELLS_PER_BLOCK = (2, 2)
# =========================================

X = []
y = []

print("\n📥 Loading eye dataset...")

for label, cls in enumerate(["closed", "open"]):
    folder = os.path.join(DATASET_DIR, cls)
    images = os.listdir(folder)

    for img_name in tqdm(images, desc=f"Processing {cls}"):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        features = hog(
            img,
            orientations=ORIENTATIONS,
            pixels_per_cell=PIXELS_PER_CELL,
            cells_per_block=CELLS_PER_BLOCK,
            block_norm="L2-Hys",
            feature_vector=True
        )

        X.append(features)
        y.append(label)

X = np.array(X)
y = np.array(y)

print(f"\n✅ Total samples loaded: {len(X)}")
print(f"📊 Feature length: {X.shape[1]} (MUST be 324)")

# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- TRAIN ----------------
print("\n🧠 Training Linear SVM...")
model = LinearSVC(max_iter=8000)
model.fit(X_train, y_train)

# ---------------- EVALUATE ----------------
preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

print("\n🎉 TRAINING COMPLETED")
print(f"🎯 Accuracy: {acc * 100:.2f}%")

# ---------------- SAVE ----------------
joblib.dump(model, "models/eye_ml_model.pkl")
joblib.dump(scaler, "models/eye_ml_scaler.pkl")

print("💾 Model & scaler saved successfully")
