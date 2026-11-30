
import os
import tensorflow as tf
from tensorflow.keras import layers, models

# Dataset folders
TRAIN_DIR = "datasets/emotion_dataset/train"
TEST_DIR = "datasets/emotion_dataset/test"

# Model save location
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = 48
BATCH_SIZE = 32
EPOCHS = 20

# Check dataset folders
if not os.path.exists(TRAIN_DIR) or not os.path.exists(TEST_DIR):
    raise FileNotFoundError("Please check the train and test dataset folders.")

# Load training images
train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)

# Load testing images
test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# Get emotion names
class_names = train_data.class_names
print("Emotion classes:", class_names)

if len(class_names) != 7:
    raise ValueError("Expected seven emotion folders. Please check your dataset.")

# Improve loading speed
AUTOTUNE = tf.data.AUTOTUNE
train_data = train_data.prefetch(buffer_size=AUTOTUNE)
test_data = test_data.prefetch(buffer_size=AUTOTUNE)

# Build CNN model
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(7, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train model
print("\nStarting emotion model training...\n")

history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=EPOCHS
)

# Evaluate model
loss, accuracy = model.evaluate(test_data)

print("\nTraining completed!")
print("Test accuracy:", round(accuracy * 100, 2), "%")

# Save trained model
model.save(os.path.join(MODEL_DIR, "emotion_model.keras"))

print("\nModel saved successfully!")
print("Location: models/emotion_model.keras")
