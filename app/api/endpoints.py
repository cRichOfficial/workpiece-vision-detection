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

@router.get("/camera/detect/apriltags/debug-image")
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

@router.get("/camera/detect/apriltags/raw")
async def detect_apriltags_raw():
    """
    Capture raw image, detect AprilTags, and return annotated raw image.
    Used for identifying tag IDs before calibration.
    """
    try:
        # Capture raw image bytes
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Process image with vision service (Raw detection)
        annotated_bytes = vision_service.detect_and_draw_raw(image_bytes)
        
        # Return as streaming response
        return StreamingResponse(io.BytesIO(annotated_bytes), media_type="image/jpeg")
    except Exception as e:
        logger.error(f"Error during raw AprilTag detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/camera/detect/rectify")
async def rectify_image():
    """
    Capture image, detect 4 tags, and return rectified top-down image.
    """
    try:
        # Capture raw image bytes
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Process image with vision service
        rectified_bytes, success = vision_service.rectify_image(image_bytes)
        
        if not success:
            raise HTTPException(status_code=400, detail="Could not find exactly 4 AprilTags for rectification.")
        
        # Return as streaming response
        return StreamingResponse(io.BytesIO(rectified_bytes), media_type="image/jpeg")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error during image rectification: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/camera/calibrate")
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

@router.get("/camera/calibration/check")
async def check_calibration():
    """
    Check the current calibration by mapping detected tags to MM.
    """
    try:
        if vision_service.homography is None:
            raise HTTPException(status_code=400, detail="Camera is not calibrated.")
            
        # Capture raw image bytes
        image_stream = camera_service.capture()
        image_bytes = image_stream.getvalue()
        
        # Get MM positions
        positions = vision_service.get_tag_positions_mm(image_bytes)
        return positions
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error checking calibration: {e}")
        raise HTTPException(status_code=500, detail=str(e))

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

@router.get("/settings/camera")
async def get_settings():
    """
    Retrieve current camera settings.
    """
    return camera_service.settings

@router.post("/settings/camera")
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
