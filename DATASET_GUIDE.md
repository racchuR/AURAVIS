# Dataset placement guide

## FER2013
Download from https://www.kaggle.com/datasets/msambare/fer2013
Extract `fer2013.csv` to `datasets/fer2013/fer2013.csv`, then run `python train_emotion.py`.
This CSV has 48x48 grayscale pixel values and seven emotion labels.

## Human Action Recognition
Find the 15-class folder-based dataset here: https://www.kaggle.com/search?q=human+action+recognition+15+classes
Place its training folders under `datasets/activity/Train/`, e.g. `Train/running/photo.jpg`, `Train/sitting/photo.jpg`. Run `python train_activity.py`.
Folder names become the activity labels. This starter trains on still images; it does not yet model motion across video frames.

## Object detection
General COCO YOLO weights are downloaded automatically on first run. This is not custom weapon detection. For custom classes, obtain a licensed Kaggle dataset with bounding-box labels and implement a separate custom YOLO training step. Check the dataset license before publication.
