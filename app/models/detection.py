from pydantic import BaseModel
from typing import List, Tuple

class DetectedObject(BaseModel):
    id: int
    bbox_mm: Tuple[float, float, float, float]  # x, y, w, h
    width_mm: float
    height_mm: float
    center_mm: Tuple[float, float]
    corners_mm: List[Tuple[float, float]] # TL, TR, BR, BL
    contour_mm: List[Tuple[float, float]]
    area_mm2: float
    rotation_deg: float

class ObjectDetectionResponse(BaseModel):
    objects: List[DetectedObject]
    count: int
    rectified_size_mm: Tuple[float, float]
