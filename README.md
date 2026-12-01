# AURAVIS — Student-Level AI Emotion, Activity and Object Tracker

This ZIP contains readable source code only. It does NOT contain datasets, trained model weights, executables or compiled files.

## Kaggle datasets
1. Emotion: https://www.kaggle.com/datasets/msambare/fer2013
   Download and place `fer2013.csv` at `datasets/fer2013/fer2013.csv`. FER2013 has seven classes: angry, disgust, fear, happy, sad, surprise, neutral.
2. Activity: https://www.kaggle.com/search?q=human+action+recognition+15+classes
   Choose a folder-based 15-class Human Action Recognition dataset. Place its training class folders under `datasets/activity/Train/`.
3. Objects: the app uses general COCO YOLO detection. Weights are downloaded by Ultralytics on first use, outside this ZIP. COCO does not reliably detect weapons. A custom licensed annotated dataset and custom training are needed for that.

Check dataset licenses before research/publication or redistribution.

## Setup (Windows, Python 3.10/3.11 recommended)
```powershell
py -3.11 -m venv venv
.env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If activation is blocked:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Train
```powershell
python train_emotion.py
python train_activity.py
```
The scripts create `models/emotion_model.keras` and `models/activity_model.keras`. Those generated binary models are not shipped in this ZIP.

## Run
```powershell
python app.py
```
Open http://127.0.0.1:5000 and allow camera access. For a phone on the same Wi-Fi, open `http://LAPTOP-IP:5000`; phone camera permissions usually require HTTPS, so use a trusted HTTPS development tunnel. Do not expose the Flask debug server publicly.

## Limitations
Emotion predictions are estimates of facial-expression patterns, not proof of a person's internal emotional state. Object detection does not infer intent. A detected object or action is not proof of wrongdoing. Human review is required for important alerts.


## Deployment

### Render Deployment
AURAVIS was initially deployed using Render. The web application was successfully built and deployed, but the free instance had insufficient memory (512 MB) to run all three AI components together:

- Emotion Recognition
- Activity Recognition
- Object Detection

This resulted in memory-related crashes during AI processing.

### Cloudflare Tunnel
To provide public access , Cloudflare Tunnel was used.

The Flask application runs locally, and Cloudflare Tunnel provides a temporary public URL to access the dashboard from other devices.

**Current deployment status:**
- Source code hosted on GitHub.
- Local application powered by Flask.
- Public access through Cloudflare Quick Tunnel.
- AI processing performed on the local machine.
- Laptop and application must remain running for public access.

**Note:** Cloudflare Quick Tunnel is currently used for demonstration purposes and is not permanent cloud hosting.