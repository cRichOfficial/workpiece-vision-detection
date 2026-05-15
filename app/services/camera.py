import io
import logging
import threading
from typing import Optional
from app.services.config_manager import ConfigManager
from app.models.settings import CameraSettings

try:
    from picamera2 import Picamera2
    PICAMERA_AVAILABLE = True
except ImportError:
    PICAMERA_AVAILABLE = False
    logging.warning("Picamera2 not found. Camera service will run in mock mode.")

logger = logging.getLogger(__name__)

class CameraService:
    def __init__(self):
        self.picam2: Optional['Picamera2'] = None
        self.lock = threading.Lock()
        self.settings = ConfigManager.load_settings()
        
        if PICAMERA_AVAILABLE:
            try:
                self.picam2 = Picamera2()
                # Initial configuration - use a fixed resolution for consistency
                config = self.picam2.create_still_configuration(main={"size": (1920, 1080)})
                self.picam2.configure(config)
                
                # Apply initial settings
                self._apply_settings()
                
                self.picam2.start()
                logger.info("Camera started successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize camera: {e}")
                self.picam2 = None
        else:
            logger.info("Mock camera initialized.")

    def _apply_settings(self):
        """
        Applies current settings to the camera hardware using set_controls.
        """
        if not self.picam2:
            return

        try:
            # Map settings to Picamera2 parameters
            analogue_gain = self.settings.iso / 100.0
            
            # Update configuration controls
            # AeEnable: False is required for manual ExposureTime and AnalogueGain to take effect
            controls = {
                "AnalogueGain": analogue_gain,
                "ExposureTime": int(self.settings.exposure_time * 1000), # Convert ms to us
                "AeEnable": False
            }
            
            self.picam2.set_controls(controls)
            logger.info(f"Applied settings: ISO={self.settings.iso}, ExposureTime={self.settings.exposure_time}ms")
        except Exception as e:
            logger.error(f"Failed to apply camera settings: {e}")

    def update_settings(self, new_settings: CameraSettings):
        """
        Updates the settings, persists them, and applies them to the camera.
        """
        with self.lock:
            self.settings = new_settings
            ConfigManager.save_settings(self.settings)
            if self.picam2:
                self._apply_settings()
            logger.info("Settings updated and persisted.")

    def capture(self) -> io.BytesIO:
        """
        Captures an image and returns it as a BytesIO object containing JPEG data.
        """
        with self.lock:
            if self.picam2:
                try:
                    # Picamera2 capture to a stream
                    stream = io.BytesIO()
                    self.picam2.capture_file(stream, format="jpeg")
                    stream.seek(0)
                    return stream
                except Exception as e:
                    logger.error(f"Capture failed: {e}")
                    raise RuntimeError(f"Camera capture failed: {e}")
            else:
                # Mock capture
                logger.info("Performing mock capture.")
                return self._generate_mock_image()

    def _generate_mock_image(self) -> io.BytesIO:
        """
        Generates a placeholder image for when the camera is not available.
        """
        from PIL import Image, ImageDraw
        img = Image.new('RGB', (640, 480), color=(73, 109, 137))
        d = ImageDraw.Draw(img)
        d.text((250, 230), "Mock Camera Image", fill=(255, 255, 0))
        
        stream = io.BytesIO()
        img.save(stream, format='JPEG')
        stream.seek(0)
        return stream

    def get_frame_stream(self):
        """
        Generator for MJPEG stream.
        """
        import time
        while True:
            try:
                # Capture frame
                stream = self.capture()
                frame = stream.getvalue()
                
                # Yield in MJPEG format
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
                
                # Small sleep to prevent 100% CPU usage in mock mode or extremely fast captures
                time.sleep(0.01)
            except Exception as e:
                logger.error(f"Streaming error: {e}")
                break

    def stop(self):
        if self.picam2:
            self.picam2.stop()
            self.picam2.close()
            logger.info("Camera stopped.")

# Singleton instance
camera_service = CameraService()
