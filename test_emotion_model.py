import tensorflow as tf

model = tf.keras.models.load_model(
    "models/emotion_model.keras"
)

print("AURAVIS Emotion Model Loaded Successfully!")

print("\nModel Input:", model.input_shape)
print("Model Output:", model.output_shape)

print("\nSeven emotion classes:")
print("Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise")