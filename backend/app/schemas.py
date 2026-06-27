from typing import List

from pydantic import BaseModel, Field


class Detection(BaseModel):
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    x1: float
    y1: float
    x2: float
    y2: float


class PredictResponse(BaseModel):
    filename: str
    image_width: int
    image_height: int
    detections: List[Detection]
    annotated_image_base64: str
    model_path: str
