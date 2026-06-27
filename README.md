# RoadGuard AI

RoadGuard AI is a small full-stack project extracted from the Colab notebook. The notebook trains a YOLOv8 pothole detector with Ultralytics and Roboflow; this repo turns that workflow into a frontend plus backend app that can be pushed to GitHub and deployed on Render.

## What is included

- `backend/`: FastAPI inference API for YOLO weights.
- `frontend/`: Vite + React upload UI for road-image inspection.
- `backend/scripts/train.py`: optional training script that recreates the notebook flow using Roboflow env vars.
- `render.yaml`: Render blueprint for deploying the stack.

## Local setup

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --app-dir .
```

Place your trained weights at `backend/weights/best.pt` or set `ROADGUARD_MODEL_PATH` to a different file.

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

By default the frontend uses `VITE_API_URL=http://127.0.0.1:8000` for local development.

## Render deployment

Use the root [render.yaml](render.yaml) file as a blueprint. It defines:

- a Python web service for the backend API
- a static site for the frontend

Before deploying, set the frontend environment variable `VITE_API_URL` to the public backend URL. The default blueprint value assumes the backend service name is `roadguardai-backend`.

After the Render deploy succeeds, commit and push the repo to GitHub, then connect the repository in Render and deploy from the blueprint.

## Training from Roboflow

Set these environment variables before running the training script:

- `ROBOFLOW_API_KEY`
- `ROBOFLOW_WORKSPACE`
- `ROBOFLOW_PROJECT`
- `ROBOFLOW_VERSION`

Then run:

```powershell
cd backend
python scripts/train.py
```

## API

- `GET /health`
- `POST /predict` with an uploaded image file
