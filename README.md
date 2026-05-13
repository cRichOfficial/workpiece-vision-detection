# Workpiece Vision Detection Service

A containerized FastAPI service for capturing images from a Raspberry Pi CSI camera using `Picamera2`.

## Features
- **API Endpoints**: Trigger captures, manage camera settings, check health, and perform image rectification/calibration/object detection.
- **Native Camera Support**: Uses `Picamera2` for high-performance image acquisition.
- **Persistent Settings**: Manual ISO and Exposure Time settings saved to disk.
- **Object Detection & Segmentation**: Background subtraction logic to isolate parts on a honeycomb bed.
- **Dockerized**: Easy deployment on Raspberry Pi with hardware access.

## Prerequisites
- Raspberry Pi with a CSI camera.
- Docker and Docker Compose installed.
- `libcamera` support enabled on the host.

## Quick Start

### 1. Clone the repository
```bash
git clone <repo-url>
cd workpiece-vision-detection
```

### 2. Run with Docker Compose
```bash
docker compose up -d
```

### 3. Access the API
- **Capture Image**: `GET http://<pi-ip>:8000/api/camera/capture`
- **Rectify Image**: `GET http://<pi-ip>:8000/api/camera/detect/rectify`
- **Calibrate Camera**: `POST http://<pi-ip>:8000/api/camera/calibrate`
- **Detect Objects**: `GET http://<pi-ip>:8000/api/camera/detect/objects`
- **Debug Objects**: `GET http://<pi-ip>:8000/api/camera/detect/objects/debug-image`
- **Settings**: `GET/POST http://<pi-ip>:8000/api/settings/camera`
- **Health Check**: `GET http://<pi-ip>:8000/api/health`

## API Reference

### `GET /api/camera/capture`
Triggers a still image capture and returns the JPEG data.

### `GET /api/camera/detect/apriltags`
Detects AprilTags and returns an annotated image with boxes and IDs.

### `GET /api/camera/detect/rectify`
Detects 4 corner AprilTags and returns a warped, top-down (rectified) image of the worksurface.
If a calibration matrix exists, it uses the calibrated MM-space for the warp.

### `POST /api/camera/calibrate`
Computes a homography matrix from pixel coordinates to real-world MM coordinates.
Expects an array of AprilTag positions in the request body.
Example body:
```json
{
  "points": [
    {"id": "0", "position_x_mm": 0, "position_y_mm": 0, "size_mm": 30}
  ]
}
}
```

### `GET /api/camera/detect/objects`
Detects objects on the worksurface using background subtraction. 
Requires a prior calibration to have been performed with an empty bed.
Returns bounding boxes and segmentation contours in millimeters.

### `GET /api/camera/detect/objects/debug-image`
Returns a 2x3 grid image showing the intermediate steps of the latest object detection pipeline (Current, Reference, Difference, Mask, and Final Result).

### `GET /api/settings/camera`
Returns the current camera settings (ISO, exposure_time in milliseconds).

### `POST /api/settings/camera`
Updates and persists the camera settings.
Example body: `{"iso": 400, "exposure_time": 50.0}`

### `GET /api/health`
Returns the status of the service and whether the camera was detected.

## Configuration
Environment variables can be set in `docker-compose.yml` or a `.env` file.
- `APP_NAME`: Name of the service.
- `PORT`: Port to run the service on.
- `HOST`: Host to bind the service to.
