import csv
from pathlib import Path

FILE_PATH = Path("outputs/detection_history.csv")
COLUMNS = ["time", "emotion", "emotion_confidence",
           "activity", "activity_confidence", "objects"]

def save_record(result):
    FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not FILE_PATH.exists()
    with FILE_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "time": result["time"],
            "emotion": result["emotion"].get("label", ""),
            "emotion_confidence": result["emotion"].get("confidence", 0),
            "activity": result["activity"].get("label", ""),
            "activity_confidence": result["activity"].get("confidence", 0),
            "objects": ", ".join(item.get("name", "") for item in result["objects"])
        })

def read_records():
    if not FILE_PATH.exists():
        return []
    with FILE_PATH.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))[-100:][::-1]
