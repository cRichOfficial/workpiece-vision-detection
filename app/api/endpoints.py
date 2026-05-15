from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
import io
import logging
from app.services.camera import camera_service, PICAMERA_AVAILABLE
from app.services.vision import vision_service
from app.models.settings import CameraSettings, CameraSettingsUpdate
from app.models.calibration import CalibrationPoint, CalibrationRequest
from app.models.detection import ObjectDetectionResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

@router.get("/health")
async def health():
    """
    Check the health of the service and camera.
    """
    return {
        "status": "ok", 
        "camera_detected": PICAMERA_AVAILABLE and camera_service.picam2 is not None,
        "mock_mode": not PICAMERA_AVAILABLE
    }

@router.get("/camera/capture")
async def capture():
    """
    Trigger a camera capture and return the image.
    """
    try:
        image_stream = camera_service.capture()
        return StreamingResponse(image_stream, media_type="image/jpeg")
    except Exception as e:
        logger.error(f"Error during capture: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/stream")
async def stream():
    """
    Returns a live MJPEG stream of the camera feed.
    """
    try:
        return StreamingResponse(
            camera_service.get_frame_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame"
        )
    except Exception as e:
        logger.error(f"Error during streaming: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/detect/apriltags")
async def detect_apriltags():
    """
    Detect AprilTags and return their real-world MM positions.
    Requires calibration to be active.
    """
    try:
        if vision_service.homography is None:
            raise HTTPException(status_code=400, detail="Camera not calibrated. Cannot compute MM positions.")
            
        # Capture raw image bytes
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Get MM positions using homography
        tags = vision_service.get_tag_positions_mm(image_bytes)
        return {"tags": tags, "count": len(tags)}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during AprilTag MM detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/apriltags/debug-image")
async def detect_apriltags_debug_image():
    """
    Detect AprilTags and return an annotated image with IDs and MM positions.
    """
    try:
        # Capture raw image bytes
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Process image with vision service (Annotate with MM if possible)
        annotated_bytes = vision_service.detect_rectified(image_bytes)
        
        # Return as streaming response
        return StreamingResponse(io.BytesIO(annotated_bytes), media_type="image/jpeg")
    except Exception as e:
        logger.error(f"Error serving AprilTag debug image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/camera/calibrate/apriltags")
async def calibrate_camera(calibration_request: CalibrationRequest):
    """
    Calibrate the camera using AprilTag MM coordinates.
    """
    try:
        # Capture raw image bytes
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Perform calibration
        result = vision_service.calibrate(image_bytes, calibration_request.points)
        return result
    except ValueError as e:
        logger.error(f"Calibration error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error during calibration: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/calibrate/apriltags")
async def get_calibration_points():
    """
    Get the AprilTag points used for the current calibration.
    """
    if vision_service.calibration_points is None:
        raise HTTPException(status_code=404, detail="No calibration data found.")
    return {"points": vision_service.calibration_points}

@router.get("/camera/detect/objects")
async def detect_objects(object_height_mm: float = 0.0, threshold_offset: int = 0, erosion_iterations: int = 0):
    """
    Detect objects on the worksurface using background subtraction.
    Accepts:
    - object_height_mm: for Z-height compensation
    - threshold_offset: to tighten/loosen the mask (+ve = tighter)
    - erosion_iterations: to shrink the mask (+ve = smaller)
    """
    try:
        # Capture raw image bytes
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Perform detection with all fine-tuning parameters
        result = vision_service.detect_objects(
            image_bytes, 
            object_height_mm=object_height_mm,
            threshold_offset=threshold_offset,
            erosion_iterations=erosion_iterations
        )
        return result
    except ValueError as e:
        logger.error(f"Object detection error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error during object detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/detect/objects/debug-image")
async def get_detection_debug_image(object_height_mm: float = 0.0, threshold_offset: int = 0, erosion_iterations: int = 0):
    """
    Perform a fresh detection and return the debug grid image.
    Useful for rapid tuning of detection parameters.
    """
    try:
        # Capture a fresh image
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Run detection (this updates the internal debug_images cache)
        vision_service.detect_objects(
            image_bytes, 
            object_height_mm=object_height_mm,
            threshold_offset=threshold_offset,
            erosion_iterations=erosion_iterations
        )
        
        # Retrieve the updated grid
        debug_grid_bytes = vision_service.get_debug_image()
        return StreamingResponse(io.BytesIO(debug_grid_bytes), media_type="image/jpeg")
    except Exception as e:
        logger.error(f"Error generating fresh debug image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/debug/reference-image")
async def get_reference_image():
    """
    Get the current reference image used for background subtraction.
    """
    try:
        image_bytes = vision_service.get_reference_image()
        if image_bytes is None:
            raise HTTPException(status_code=404, detail="No reference image available. Please calibrate.")
        return StreamingResponse(io.BytesIO(image_bytes), media_type="image/jpeg")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error serving reference image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/settings")
async def get_settings():
    """
    Retrieve current camera settings.
    """
    return camera_service.settings

@router.post("/camera/settings")
async def update_settings(settings_update: CameraSettingsUpdate):
    """
    Update camera settings.
    """
    try:
        current = camera_service.settings.copy()
        # Update only provided fields
        update_data = settings_update.dict(exclude_unset=True)
        new_settings = CameraSettings(**{**current.dict(), **update_data})
        
        camera_service.update_settings(new_settings)
        return new_settings
    except Exception as e:
        logger.error(f"Error updating settings: {e}")
        raise HTTPException(status_code=500, detail=str(e))
