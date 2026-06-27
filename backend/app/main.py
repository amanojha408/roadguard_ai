from __future__ import annotations

import base64
import os
import shutil
import tempfile
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .model import ModelNotFoundError, get_model, resolve_model_path
from .schemas import Detection, PredictResponse

app = FastAPI(title="RoadGuard AI API", version="1.0.0")

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, object]:
    model_path = resolve_model_path()
    return {
        "status": "ok",
        "model_path": str(model_path),
        "model_exists": model_path.exists(),
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
) -> PredictResponse:
    suffix = Path(file.filename or "upload.jpg").suffix or ".jpg"
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            shutil.copyfileobj(file.file, temp_file)
            temp_path = Path(temp_file.name)

        try:
            model = get_model()
        except ModelNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        results = model.predict(source=str(temp_path), conf=conf, verbose=False)
        result = results[0]

        detections: list[Detection] = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                confidence = round(float(box.conf.item()), 4)
                x1, y1, x2, y2 = [round(float(value), 2) for value in box.xyxy[0].tolist()]
                detections.append(
                    Detection(
                        class_name=result.names[class_id],
                        confidence=confidence,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                    )
                )

        annotated = result.plot()
        annotated_rgb = annotated[:, :, ::-1]
        annotated_image = Image.fromarray(annotated_rgb)
        buffer = BytesIO()
        annotated_image.save(buffer, format="JPEG", quality=92)
        annotated_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

        with Image.open(temp_path) as original_image:
            width, height = original_image.size

        return PredictResponse(
            filename=file.filename or "upload.jpg",
            image_width=width,
            image_height=height,
            detections=detections,
            annotated_image_base64=annotated_b64,
            model_path=str(resolve_model_path()),
        )
    finally:
        await file.close()
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
