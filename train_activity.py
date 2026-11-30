
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets" / "activity_processed"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "activity_model.keras"
CLASS_PATH = MODEL_DIR / "activity_classes.txt"

IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42

if not TRAIN_DIR.exists() or not TEST_DIR.exists():
    raise FileNotFoundError("Run prepare_activity_dataset.py first.")

print("Loading activity dataset...")

train_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.20,
    subset="training",
    seed=SEED,
    label_mode="int"
)

val_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.20,
    subset="validation",
    seed=SEED,
    label_mode="int"
)

test_raw = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int"
)

class_names = train_raw.class_names
num_classes = len(class_names)

if class_names != val_raw.class_names or class_names != test_raw.class_names:
    raise ValueError("Dataset class folders do not match.")

print("\nClasses:", class_names)

AUTOTUNE = tf.data.AUTOTUNE

def prepare_images(images, labels):
    images = preprocess_input(tf.cast(images, tf.float32))
    return images, labels

train_ds = train_raw.map(
    prepare_images, num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

val_ds = val_raw.map(
    prepare_images, num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

test_ds = test_raw.map(
    prepare_images, num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

# Data augmentation
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
])

# Load MobileNetV2 pretrained on ImageNet
print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

# Stage 1: Freeze pretrained feature extractor
base_model.trainable = False

inputs = layers.Input(shape=(160, 160, 3))
x = augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.35)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    ),
    ModelCheckpoint(
        str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True
    )
]

print("\nSTAGE 1: Training classification layers")

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=12,
    callbacks=callbacks
)

# Stage 2: Fine-tune final MobileNetV2 layers
print("\nSTAGE 2: Fine-tuning MobileNetV2")

base_model.trainable = True

# Freeze earlier layers; fine-tune only the final 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    ),
    ModelCheckpoint(
        str(MODEL_PATH),
        monitor="val_accuracy",
        save_best_only=True
    )
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=fine_tune_callbacks
)

# Load the best saved model
print("\nLoading best model...")
best_model = tf.keras.models.load_model(MODEL_PATH)

print("\nEvaluating on separate test images...")
test_loss, test_accuracy = best_model.evaluate(test_ds)

CLASS_PATH.write_text(
    "\n".join(class_names),
    encoding="utf-8"
)

print("\nMOBILENETV2 TRAINING COMPLETED!")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")
print(f"Test loss: {test_loss:.4f}")
print("Model:", MODEL_PATH)
print("Classes:", CLASS_PATH)
