import cv2
import time
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# --- Configuration ---
# Face Detection Settings
DESIRED_FPS = 5
CAMERA_INDEX = 0  # Typically 0 for the default webcam
FRAME_DELAY_MS = int((1.0 / DESIRED_FPS) * 1000)

# Classification Settings
MODEL_PATH = 'model.pth'  # The path where you saved your model weights
NUM_CLASSES = 2  # Blood or No_blood
CLASS_NAMES = {0: 'Blood', 1: 'No_Blood'}  # Map the index to the class name

# Set up device for PyTorch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 1. Define the Model Architecture ---
def get_vgg_model(num_classes):
    """Load VGG16 model with custom classifier for binary classification"""
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    
    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace the final classifier layer
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
    return model

# --- 2. Define Image Transformation ---
inference_transforms = transforms.Compose([
    transforms.Resize((224, 224)),  # VGG expects 224x224
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- 3. Load Model Weights ---
try:
    model = get_vgg_model(NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    model.to(device)
    print(f"Successfully loaded model from {MODEL_PATH}")
except FileNotFoundError:
    print(f"Error: Model file '{MODEL_PATH}' not found. Make sure the file exists.")
    exit()
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# --- 4. Prediction Function ---
def classify_face(face_image, model, transform, class_names, device):
    """Classifies a face image (numpy array) using the loaded model"""
    try:
        # Convert BGR (OpenCV) to RGB (PIL)
        face_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(face_rgb)
        
        # Apply transformations
        image_tensor = transform(pil_image)
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0).to(device)
        
        # Run prediction
        with torch.no_grad():
            output = model(image_tensor)
        
        # Get probabilities
        probabilities = torch.softmax(output, dim=1)
        
        # Get predicted class
        _, predicted_index = torch.max(probabilities, 1)
        
        predicted_class = class_names[predicted_index.item()]
        confidence = probabilities[0][predicted_index].item()
        
        return predicted_class, confidence
        
    except Exception as e:
        print(f"Error during classification: {e}")
        return "Error", 0.0

# --- 5. Initial Setup ---
# Load the pre-trained Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Access the webcam
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"Error: Could not open camera with index {CAMERA_INDEX}.")
    exit()

print(f"Camera opened successfully. Running at a target of {DESIRED_FPS} FPS.")
print("Press 'q' to exit the video feed.")

# --- Main Video Processing Loop ---
frame_count = 0
last_time = time.time()

while True:
    # Read a frame from the camera
    ret, frame = cap.read()

    if not ret:
        print("Error: Can't receive frame (stream end?). Exiting ...")
        break

    # Convert the frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # Process each detected face
    if len(faces) > 0:
        for (x, y, w, h) in faces:
            # Crop the face region
            cropped_face = frame[y:y+h, x:x+w]
            
            # Classify the cropped face
            predicted_class, confidence = classify_face(
                cropped_face, model, inference_transforms, CLASS_NAMES, device
            )
            
            # Choose color based on classification
            if predicted_class == "Blood":
                color = (0, 0, 255)  # Red for Blood
                label_text = f"Blood ({confidence*100:.1f}%)"
            elif predicted_class == "No_Blood":
                color = (0, 255, 0)  # Green for No_Blood
                label_text = f"No_Blood ({confidence*100:.1f}%)"
            else:
                color = (255, 0, 0)  # Blue for Error
                label_text = "Error"
            
            # Draw rectangle around the face
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Add label above the rectangle
            cv2.putText(frame, label_text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        print(f"Frame {frame_count}: Detected and classified {len(faces)} face(s).")
    else:
        print(f"Frame {frame_count}: No faces detected.")

    # Display the resulting frame with face outlines and classifications
    cv2.imshow('Face Detection & Classification (Press Q to Quit)', frame)
    frame_count += 1

    # Frame Rate Control
    key = cv2.waitKey(FRAME_DELAY_MS) & 0xFF
    
    if key == ord('q'):
        break
    
    # Optional: Display the actual FPS being achieved
    current_time = time.time()
    elapsed = current_time - last_time
    if elapsed > 0:
        actual_fps = 1.0 / elapsed
        # print(f"Actual FPS: {actual_fps:.2f}")
    last_time = current_time

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
print("Script finished. Camera released.")
