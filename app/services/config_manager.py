import json
import os
import logging
from app.models.settings import CameraSettings

logger = logging.getLogger(__name__)

CONFIG_DIR = os.environ.get("CONFIG_DIR", "/app/config")
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")

class ConfigManager:
    @staticmethod
    def load_settings() -> CameraSettings:
        """
        Loads settings from the JSON file. Returns default settings if file doesn't exist.
        """
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    data = json.load(f)
                    return CameraSettings(**data)
            except Exception as e:
                logger.error(f"Failed to load settings from {CONFIG_FILE}: {e}")
        
        # Return defaults if not found or failed to load
        return CameraSettings()

    @staticmethod
    def save_settings(settings: CameraSettings):
        """
        Saves settings to the JSON file.
        """
        try:
            # Ensure directory exists
            os.makedirs(CONFIG_DIR, exist_ok=True)
            with open(CONFIG_FILE, "w") as f:
                json.dump(settings.dict(), f, indent=4)
            logger.info(f"Settings saved to {CONFIG_FILE}")
        except Exception as e:
            logger.error(f"Failed to save settings to {CONFIG_FILE}: {e}")
            raise RuntimeError(f"Could not save settings: {e}")

    @staticmethod
    def load_calibration():
        """
        Loads calibration data from JSON.
        """
        cal_file = os.path.join(CONFIG_DIR, "calibration.json")
        if os.path.exists(cal_file):
            try:
                with open(cal_file, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load calibration from {cal_file}: {e}")
        return None

    @staticmethod
    def save_calibration(data: dict):
        """
        Saves calibration data to JSON.
        """
        cal_file = os.path.join(CONFIG_DIR, "calibration.json")
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            with open(cal_file, "w") as f:
                json.dump(data, f, indent=4)
            logger.info(f"Calibration saved to {cal_file}")
        except Exception as e:
            logger.error(f"Failed to save calibration to {cal_file}: {e}")
            raise RuntimeError(f"Could not save calibration: {e}")
