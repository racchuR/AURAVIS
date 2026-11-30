model = None

def detect_objects(frame):
    global model
    try:
        if model is None:
            from ultralytics import YOLO
            # Ultralytics downloads this weight to its own cache on first run.
            model = YOLO("yolov8n.pt")
        predictions = model.predict(frame, imgsz=640, conf=0.35, verbose=False)
        found = []
        for result in predictions:
            for box in result.boxes:
                class_id = int(box.cls[0])
                found.append({
                    "name": result.names[class_id],
                    "confidence": round(float(box.conf[0]) * 100, 2)
                })
        return found[:20]
    except Exception as error:
        return [{"name": "Object model unavailable", "confidence": 0,
                 "message": str(error)}]
