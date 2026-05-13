from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime

class CalibrationPoint(BaseModel):
    id: str
    position_x_mm: float
    position_y_mm: float
    size_mm: float

class CalibrationRequest(BaseModel):
    points: List[CalibrationPoint]

class CalibrationResult(BaseModel):
    homography_matrix: List[List[float]]
    calibrated_at: datetime
    output_width_mm: float
    output_height_mm: float
    error_px: Optional[float] = None
