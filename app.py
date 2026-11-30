from flask import Flask, render_template, request, jsonify
import base64
import cv2
import numpy as np
from datetime import datetime
from modules.emotion import predict_emotion
from modules.activity import predict_activity
from modules.objects import detect_objects
from modules.history import save_record, read_records

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/analyze", methods=["POST"])
def analyze_frame():
    data = request.get_json(silent=True) or {}
    image_text = data.get("image", "")
    if "," in image_text:
        image_text = image_text.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(image_text)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    except Exception:
        return jsonify({"error": "Could not read camera image"}), 400
    if frame is None:
        return jsonify({"error": "Empty camera frame"}), 400

    result = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "emotion": predict_emotion(frame),
        "activity": predict_activity(frame),
        "objects": detect_objects(frame)
    }
    save_record(result)
    return jsonify(result)

@app.route("/api/history")
def history():
    return jsonify(read_records())

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
