from pydantic import BaseModel
from typing import Optional

class CameraSettings(BaseModel):
    iso: int = 200
    exposure_time: float = 40.0  # in milliseconds
    camera_mounting_height_mm: float = 360.0

class CameraSettingsUpdate(BaseModel):
    iso: Optional[int] = None
    exposure_time: Optional[float] = None
    camera_mounting_height_mm: Optional[float] = None
