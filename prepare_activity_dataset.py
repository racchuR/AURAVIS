
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

# AURAVIS project paths
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "datasets" / "activity_dataset"

IMAGE_DIR = DATASET_DIR / "train"
CSV_FILE = DATASET_DIR / "Training_set.csv"

OUTPUT_DIR = PROJECT_DIR / "datasets" / "activity_processed"

# Keep the same split every time
random.seed(42)
TEST_RATIO = 0.20


def clean_label(label):
    label = label.strip().lower()
    label = re.sub(r"[^a-z0-9]+", "_", label)
    return label.strip("_")


def main():
    if not CSV_FILE.exists():
        print("ERROR: Training_set.csv not found!")
        return

    if not IMAGE_DIR.exists():
        print("ERROR: Training images folder not found!")
        return

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        print("ERROR: Output folder already contains files.")
        print("Rename or remove activity_processed before running again.")
        return

    # Read the CSV
    grouped_images = defaultdict(list)

    with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            print("ERROR: CSV has no column headings.")
            return

        columns = {name.strip().lower(): name for name in reader.fieldnames}

        if "filename" not in columns or "label" not in columns:
            print("ERROR: CSV must contain filename and label columns.")
            return

        for row in reader:
            filename = row[columns["filename"]].strip()
            label = clean_label(row[columns["label"]])

            if not filename or not label:
                continue

            image_path = IMAGE_DIR / filename

            if image_path.exists():
                grouped_images[label].append(image_path)

    if not grouped_images:
        print("ERROR: No matching images found. Check the CSV filenames.")
        return

    print("\nPreparing activity dataset...\n")

    total_train = 0
    total_test = 0

    for label, images in sorted(grouped_images.items()):
        random.shuffle(images)

        # Keep at least one image for training
        if len(images) >= 2:
            test_count = max(1, round(len(images) * TEST_RATIO))
        else:
            test_count = 0

        test_images = images[:test_count]
        train_images = images[test_count:]

        train_folder = OUTPUT_DIR / "train" / label
        test_folder = OUTPUT_DIR / "test" / label

        train_folder.mkdir(parents=True, exist_ok=True)
        test_folder.mkdir(parents=True, exist_ok=True)

        for image in train_images:
            shutil.copy2(image, train_folder / image.name)

        for image in test_images:
            shutil.copy2(image, test_folder / image.name)

        total_train += len(train_images)
        total_test += len(test_images)

        print(
            f"{label}: "
            f"Training={len(train_images)}, "
            f"Testing={len(test_images)}"
        )

    print("\nDATASET PREPARATION COMPLETED!")
    print("Training images:", total_train)
    print("Testing images:", total_test)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
