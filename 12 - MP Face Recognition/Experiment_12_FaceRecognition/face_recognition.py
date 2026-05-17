# ============================================================
# Experiment 12: Human Face Recognition
# Using CNN with OpenCV + TensorFlow/Keras
# ============================================================

# ---- Step 1: Import Libraries ----
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

print("TensorFlow Version:", tf.__version__)
print("OpenCV Version:", cv2.__version__)

# ---- Step 2: Set Dataset Path ----
# =============================================================
# IMPORTANT: Organize your dataset in this structure:
#
# dataset/
# ├── Person_1/
# │   ├── img1.jpg
# │   ├── img2.jpg
# │   └── ... (at least 20-30 images per person)
# ├── Person_2/
# │   ├── img1.jpg
# │   └── ...
# └── Person_3/
#     └── ...
#
# You can use:
# 1. LFW Dataset: http://vis-www.cs.umass.edu/lfw/
# 2. Your own photos (take 20-30 photos per person)
# 3. AT&T Face Database (ORL)
# =============================================================

# >>>>>> CHANGE THIS PATH TO YOUR DATASET <<<<<<
DATASET_DIR = 'dataset'

# Image parameters
IMG_HEIGHT = 100
IMG_WIDTH = 100
EPOCHS = 25

# ---- Step 3: Load and Preprocess Data ----
def load_dataset(dataset_path):
    """Load images from directory structure and preprocess them."""
    images = []
    labels = []
    class_names = []
    
    # Get all person directories
    for person_name in sorted(os.listdir(dataset_path)):
        person_dir = os.path.join(dataset_path, person_name)
        
        if not os.path.isdir(person_dir):
            continue
            
        class_names.append(person_name)
        
        # Load all images for this person
        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                continue
            
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Detect and crop face using Haar Cascade
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) > 0:
                # Crop the first detected face
                x, y, w, h = faces[0]
                face = img[y:y+h, x:x+w]
            else:
                # Use full image if no face detected
                face = img
            
            # Resize to standard size
            face = cv2.resize(face, (IMG_WIDTH, IMG_HEIGHT))
            
            # Normalize pixel values to [0, 1]
            face = face / 255.0
            
            images.append(face)
            labels.append(person_name)
    
    return np.array(images), np.array(labels), class_names

print("Loading dataset...")

# Check if dataset directory exists
if os.path.exists(DATASET_DIR):
    X, y_labels, class_names = load_dataset(DATASET_DIR)
    
    print(f"Total images loaded: {len(X)}")
    print(f"Number of classes (persons): {len(class_names)}")
    print(f"Classes: {class_names}")
    print(f"Image shape: {X[0].shape}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_labels)
    NUM_CLASSES = len(class_names)
    
    # Convert to one-hot encoding
    y = tf.keras.utils.to_categorical(y_encoded, NUM_CLASSES)
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

else:
    # ---- DEMO MODE: Use a synthetic dataset ----
    print(f"\nWARNING: Dataset directory '{DATASET_DIR}' not found!")
    print("Running in DEMO MODE with random data.")
    print("Please provide your face dataset to run the full experiment.")
    
    NUM_CLASSES = 5
    class_names = [f"Person_{i+1}" for i in range(NUM_CLASSES)]
    
    # Generate random data for demonstration
    X_train = np.random.rand(200, IMG_HEIGHT, IMG_WIDTH, 3)
    X_test = np.random.rand(50, IMG_HEIGHT, IMG_WIDTH, 3)
    y_train = tf.keras.utils.to_categorical(
        np.random.randint(0, NUM_CLASSES, 200), NUM_CLASSES
    )
    y_test = tf.keras.utils.to_categorical(
        np.random.randint(0, NUM_CLASSES, 50), NUM_CLASSES
    )
    
    print(f"Demo classes: {class_names}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

# ---- Step 4: Visualize Sample Images ----
plt.figure(figsize=(12, 4))
for i in range(min(5, len(X_train))):
    plt.subplot(1, 5, i+1)
    plt.imshow(X_train[i])
    class_idx = np.argmax(y_train[i])
    plt.title(class_names[class_idx], fontsize=8)
    plt.axis('off')
plt.suptitle('Sample Training Images')
plt.tight_layout()
plt.savefig('sample_faces.png', dpi=100, bbox_inches='tight')
plt.show()

# ---- Step 5: Build the CNN Model ----
model = Sequential([
    # Conv Block 1
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    MaxPooling2D(2, 2),
    
    # Conv Block 2
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # Conv Block 3
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # Flatten and Dense layers
    Flatten(),
    Dropout(0.5),          # Prevent overfitting
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(NUM_CLASSES, activation='softmax')  # Output: probability per person
])

# ---- Step 6: Compile the Model ----
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ---- Step 7: Data Augmentation ----
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)

# ---- Step 8: Train the Model ----
print("\nTraining the model...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=EPOCHS,
    validation_data=(X_test, y_test),
    verbose=1
)

# ---- Step 9: Evaluate the Model ----
print("\n" + "="*50)
print(" Model Evaluation")
print("="*50)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

# ---- Step 10: Plot Training History ----
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', color='blue')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss', color='blue')
plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
plt.show()

# ---- Step 11: Make Predictions ----
print("\n" + "="*50)
print(" Sample Predictions")
print("="*50)

predictions = model.predict(X_test[:10])

for i in range(min(10, len(X_test))):
    pred_class = class_names[np.argmax(predictions[i])]
    actual_class = class_names[np.argmax(y_test[i])]
    confidence = np.max(predictions[i]) * 100
    status = "✓" if pred_class == actual_class else "✗"
    print(f"  Actual: {actual_class:15s}  Predicted: {pred_class:15s}  ({confidence:.1f}%)  {status}")

# ---- Step 12: Prediction Visualization ----
plt.figure(figsize=(15, 6))
for i in range(min(10, len(X_test))):
    plt.subplot(2, 5, i+1)
    plt.imshow(X_test[i])
    pred_class = class_names[np.argmax(predictions[i])]
    actual_class = class_names[np.argmax(y_test[i])]
    color = 'green' if pred_class == actual_class else 'red'
    plt.title(f"P:{pred_class}", color=color, fontsize=7)
    plt.axis('off')
plt.suptitle('Predictions (Green=Correct, Red=Wrong)')
plt.tight_layout()
plt.savefig('face_predictions.png', dpi=100, bbox_inches='tight')
plt.show()

# ---- Step 13: Save the Model ----
model.save('face_recognition_model.h5')
print("\nModel saved as 'face_recognition_model.h5'")

# ---- Step 14: Webcam Face Recognition (Optional) ----
# Uncomment the code below to test with webcam
"""
print("\\nStarting Webcam Face Recognition...")
print("Press 'q' to quit")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    for (x, y, w, h) in faces:
        # Crop and preprocess face
        face = frame[y:y+h, x:x+w]
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(face_rgb, (IMG_WIDTH, IMG_HEIGHT))
        face_normalized = face_resized / 255.0
        face_input = np.expand_dims(face_normalized, axis=0)
        
        # Predict
        prediction = model.predict(face_input, verbose=0)
        predicted_class = class_names[np.argmax(prediction)]
        confidence = np.max(prediction) * 100
        
        # Draw rectangle and label
        color = (0, 255, 0) if confidence > 70 else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        label = f"{predicted_class} ({confidence:.1f}%)"
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, color, 2)
    
    cv2.imshow('Face Recognition', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

print("\n" + "="*50)
print(" Face Recognition Experiment Completed!")
print("="*50)
