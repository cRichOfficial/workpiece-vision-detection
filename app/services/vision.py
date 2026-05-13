import cv2
import numpy as np
import logging
import os
from typing import List, Tuple, Dict, Optional
from app.services.config_manager import ConfigManager, CONFIG_DIR
from app.models.calibration import CalibrationPoint, CalibrationResult
from app.models.detection import DetectedObject, ObjectDetectionResponse
from datetime import datetime
try:
    from pupil_apriltags import Detector
    APRILTAG_AVAILABLE = True
except ImportError:
    APRILTAG_AVAILABLE = False
    logging.warning("pupil-apriltags not found. Vision service will run in mock mode.")

logger = logging.getLogger(__name__)

class VisionService:
    def __init__(self):
        self.detector = None
        self.homography = None
        self.warping_matrix = None
        self.reference_image = None
        self.output_width_mm = 500.0 # Default fallback
        self.output_height_mm = 500.0
        self.debug_images = {} # Stores latest pipeline steps
        
        # Load calibration if available
        cal_data = ConfigManager.load_calibration()
        if cal_data:
            self.homography = np.array(cal_data["homography_matrix"])
            self.output_width_mm = cal_data.get("output_width_mm", 500.0)
            self.output_height_mm = cal_data.get("output_height_mm", 500.0)
            logger.info(f"Loaded calibration. Bounds: {self.output_width_mm}x{self.output_height_mm}mm")
            # Invert H to get initial W
            ret, self.warping_matrix = cv2.invert(self.homography)
            
        # Load reference image if available
        ref_path = os.path.join(CONFIG_DIR, "reference.jpg")
        if os.path.exists(ref_path):
            self.reference_image = cv2.imread(ref_path)
            logger.info("Loaded reference image.")

        if APRILTAG_AVAILABLE:
            try:
                self.detector = Detector(families="tag36h11")
                logger.info("AprilTag detector initialized.")
            except Exception as e:
                logger.error(f"Failed to initialize AprilTag detector: {e}")
                self.detector = None

    def _get_detections(self, img: np.ndarray) -> List:
        if not self.detector: return []
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return self.detector.detect(gray)

    def detect_and_draw(self, image_bytes: bytes) -> bytes:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: return image_bytes
        detections = self._get_detections(img)
        for tag in detections:
            corners = tag.corners.astype(int)
            for i in range(4):
                cv2.line(img, tuple(corners[i]), tuple(corners[(i + 1) % 4]), (0, 255, 0), 3)
            tag_id = str(tag.tag_id)
            pos = (corners[0][0], corners[0][1] - 20)
            cv2.putText(img, f"ID: {tag_id}", pos, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 7)
            cv2.putText(img, f"ID: {tag_id}", pos, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        _, buffer = cv2.imencode('.jpg', img)
        return buffer.tobytes()

    def detect_and_draw_raw(self, image_bytes: bytes) -> bytes:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        detections = self._get_detections(img)
        for tag in detections:
            corners = tag.corners.astype(int)
            for i in range(4):
                cv2.line(img, tuple(corners[i]), tuple(corners[(i + 1) % 4]), (0, 255, 0), 4)
            tag_id = str(tag.tag_id)
            pos = (corners[0][0], corners[0][1] - 20)
            cv2.putText(img, f"ID: {tag_id}", pos, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 8)
            cv2.putText(img, f"ID: {tag_id}", pos, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        _, buffer = cv2.imencode('.jpg', img)
        return buffer.tobytes()

    def calibrate(self, image_bytes: bytes, points: List[CalibrationPoint]) -> CalibrationResult:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: raise ValueError("Failed to decode image.")
        detections = self._get_detections(img)
        if not detections: raise ValueError("No AprilTags detected.")
        pixel_pts = []
        mm_pts = []
        det_map = {str(d.tag_id): d for d in detections}
        for p in points:
            if p.id in det_map:
                pixel_pts.append(det_map[p.id].center)
                mm_pts.append([p.position_x_mm, p.position_y_mm])
        if len(pixel_pts) < 4: raise ValueError("Need 4 tags.")
        pixel_pts = np.array(pixel_pts, dtype="float32")
        mm_pts = np.array(mm_pts, dtype="float32")
        
        # 1. Homography (Pixels -> MM)
        if len(pixel_pts) == 4: H = cv2.getPerspectiveTransform(pixel_pts, mm_pts)
        else: H, _ = cv2.findHomography(pixel_pts, mm_pts, cv2.RANSAC, 5.0)
        self.homography = H.astype("float32")

        # 2. Warping Matrix (MM -> Pixels) with Flip
        self.output_width_mm = float(np.max(mm_pts[:, 0]))
        self.output_height_mm = float(np.max(mm_pts[:, 1]))
        mm_pts_warp = mm_pts.copy()
        mm_pts_warp[:, 1] = self.output_height_mm - mm_pts_warp[:, 1] # Flip Y for image space
        
        if len(pixel_pts) == 4: W = cv2.getPerspectiveTransform(mm_pts_warp, pixel_pts)
        else: W, _ = cv2.findHomography(mm_pts_warp, pixel_pts, cv2.RANSAC, 5.0)
        self.warping_matrix = W.astype("float32")
        
        # Save reference
        rectified_bytes, success = self.rectify_image(image_bytes)
        if success:
            ref_nparr = np.frombuffer(rectified_bytes, np.uint8)
            self.reference_image = cv2.imdecode(ref_nparr, cv2.IMREAD_COLOR)
            cv2.imwrite(os.path.join(CONFIG_DIR, "reference.jpg"), self.reference_image)

        result = CalibrationResult(
            homography_matrix=self.homography.tolist(),
            calibrated_at=datetime.now(),
            output_width_mm=self.output_width_mm,
            output_height_mm=self.output_height_mm
        )
        import json
        ConfigManager.save_calibration(json.loads(result.json()))
        return result

    def rectify_image(self, image_bytes: bytes) -> Tuple[bytes, bool]:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: return image_bytes, False
        if self.warping_matrix is not None:
            try:
                out_size = (int(self.output_width_mm), int(self.output_height_mm))
                warped = cv2.warpPerspective(img, self.warping_matrix, out_size)
                if warped.max() > 0:
                    _, buffer = cv2.imencode('.jpg', warped)
                    return buffer.tobytes(), True
            except Exception as e:
                logger.error(f"Warp failed: {e}")
        
        # Fallback
        detections = self._get_detections(img)
        if len(detections) == 4:
            pts = np.array([tag.center for tag in detections], dtype="float32")
            rect = self._order_points(pts)
            dst = np.array([[0, 0], [400, 0], [400, 400], [0, 400]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (400, 400))
            _, buffer = cv2.imencode('.jpg', warped)
            return buffer.tobytes(), True
        return image_bytes, False

    def detect_rectified(self, image_bytes: bytes) -> bytes:
        nparr = np.frombuffer(image_bytes, np.uint8)
        raw_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        detections = self._get_detections(raw_img)
        rectified_bytes, success = self.rectify_image(image_bytes)
        if not success: return self.detect_and_draw(image_bytes)
        rect_nparr = np.frombuffer(rectified_bytes, np.uint8)
        rect_img = cv2.imdecode(rect_nparr, cv2.IMREAD_COLOR)
        h, w = rect_img.shape[:2]
        pts = np.array([d.center for d in detections], dtype="float32")
        rect_pts = self._order_points(pts)
        ordered_ids = []
        for p in rect_pts:
            best_id, min_dist = "?", 1e9
            for d in detections:
                dist = np.linalg.norm(d.center - p)
                if dist < min_dist: min_dist, best_id = dist, d.tag_id
            ordered_ids.append(best_id)
        corners = [(0, 0), (w, 0), (w, h), (0, h)]
        for i, pos in enumerate(corners):
            cv2.circle(rect_img, pos, 20, (0, 255, 0), 3)
            tid = ordered_ids[i] if i < len(ordered_ids) else "?"
            tpos = (10, 40) if i == 0 else (w - 150, 40) if i == 1 else (w - 150, h - 10) if i == 2 else (10, h - 10)
            cv2.putText(rect_img, f"ID: {tid}", tpos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        _, buffer = cv2.imencode('.jpg', rect_img)
        return buffer.tobytes()

    def pixels_to_mm(self, px_x: float, px_y: float) -> Tuple[float, float]:
        if self.homography is None: raise ValueError("Not calibrated.")
        p = np.array([px_x, px_y, 1.0], dtype="float32").reshape(3, 1)
        res = np.dot(self.homography, p)
        return float(res[0][0]/res[2][0]), float(res[1][0]/res[2][0])

    def get_tag_positions_mm(self, image_bytes: bytes) -> List[Dict]:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        detections = self._get_detections(img)
        results = []
        for det in detections:
            x, y = self.pixels_to_mm(det.center[0], det.center[1])
            results.append({"id": str(det.tag_id), "x_mm": round(x, 2), "y_mm": round(y, 2)})
        return results

    def detect_objects(self, image_bytes: bytes, object_height_mm: float = 0.0, 
                       threshold_offset: int = 0, erosion_iterations: int = 0) -> ObjectDetectionResponse:
        """
        Detects objects using background subtraction on the rectified image.
        Applies Z-height compensation and fine-tuning parameters for mask tightness.
        """
        if self.homography is None or self.reference_image is None:
            raise ValueError("Vision service not calibrated or reference image missing.")

        # Load camera mounting height
        from app.services.camera import camera_service
        cam_h = getattr(camera_service.settings, 'camera_mounting_height_mm', 360.0)
        
        # Calculate scale correction factor
        scale_correction = (cam_h - object_height_mm) / cam_h if cam_h > 0 else 1.0
        
        nparr = np.frombuffer(image_bytes, np.uint8)
        raw_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        rect_bytes, success = self.rectify_image(image_bytes)
        if not success:
            raise ValueError("Failed to rectify image.")
        
        curr = cv2.imdecode(np.frombuffer(rect_bytes, np.uint8), cv2.IMREAD_COLOR)
        if curr.shape != self.reference_image.shape:
            self.reference_image = cv2.resize(self.reference_image, (curr.shape[1], curr.shape[0]))
            
        diff = cv2.absdiff(curr, self.reference_image)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply Threshold with Offset
        otsu_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        final_thresh = max(0, min(255, otsu_thresh + threshold_offset))
        _, mask = cv2.threshold(blurred, final_thresh, 255, cv2.THRESH_BINARY)
        
        # Apply Erosion to tighten the mask
        if erosion_iterations > 0:
            mask = cv2.erode(mask, None, iterations=erosion_iterations)
            
        # Morphological Closing: Fills small holes and connects fragments
        # Use a larger kernel (7x7) to ensure fragments are bridged
        kernel_close = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
            
        # Morphological Opening: Removes small noise dots
        kernel_open = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objs = []
        annotated = curr.copy()
        
        # Assume camera is centered over the 400x400 workspace
        cam_center_x = self.output_width_mm / 2.0
        cam_center_y = self.output_height_mm / 2.0
        
        oid = 0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 100: continue
            
            x, y, w, h = cv2.boundingRect(cnt)
            
            # No margin check needed as tags are part of the reference background
            oid += 1
            
            # 1. Image Space Center (pixels = mm in rectified image)
            img_cx = x + w/2.0
            img_cy = y + h/2.0
            
            # 2. Physical Space Center (Origin: Bottom-Left)
            phys_cx = img_cx
            phys_cy = self.output_height_mm - img_cy
            
            # 3. Rotation & True Dimension Detection
            # minAreaRect returns ((center_x, center_y), (width, height), angle)
            # We use rw, rh for the TRUE object dimensions regardless of tilt.
            rect = cv2.minAreaRect(cnt)
            (rcx, rcy), (rw, rh), rangle = rect
            
            # Logic to normalize angle so 0 is "Straight Up"
            if rw < rh:
                angle_deg = rangle
                true_w, true_h = rw, rh
            else:
                angle_deg = rangle + 90
                true_w, true_h = rh, rw # Swap to keep consistent with vertical orientation
            
            if angle_deg > 90:
                angle_deg -= 180
                
            # 4. Apply Z-Height Compensation to True Dimensions
            real_w = true_w * scale_correction
            real_h = true_h * scale_correction
            
            # Position scale is relative to the camera's optical axis
            real_cx = cam_center_x + (phys_cx - cam_center_x) * scale_correction
            real_cy = cam_center_y + (phys_cy - cam_center_y) * scale_correction
            
            objs.append(DetectedObject(
                id=oid,
                bbox_mm=(float(x), float(y), float(w), float(h)),
                width_mm=float(real_w),
                height_mm=float(real_h),
                center_mm=(float(real_cx), float(real_cy)),
                corners_mm=[
                    (float(real_cx - real_w/2), float(real_cy + real_h/2)),
                    (float(real_cx + real_w/2), float(real_cy + real_h/2)),
                    (float(real_cx + real_w/2), float(real_cy - real_h/2)),
                    (float(real_cx - real_w/2), float(real_cy - real_h/2))
                ],
                contour_mm=[(float(p[0][0]), float(p[0][1])) for p in cnt],
                area_mm2=float(area * (scale_correction**2)),
                rotation_deg=float(angle_deg)
            ))
            
            # Draw on annotated image
            cv2.drawContours(annotated, [cnt], -1, (0, 255, 0), 2)
            
            # Draw rotated bounding box
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            cv2.drawContours(annotated, [box], 0, (255, 255, 0), 2)
            
            label_main = f"OBJ {oid}: {real_w:.1f}x{real_h:.1f}mm"
            label_sub1 = f"Pos: {real_cx:.1f}, {real_cy:.1f} | Rot: {angle_deg:.1f}deg"
            label_sub2 = f"Z={object_height_mm} | Thresh+{threshold_offset} | Ero={erosion_iterations}"
            
            def put_outlined_text(img, text, pos, font_scale, color, thickness):
                cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 4)
                cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

            put_outlined_text(annotated, label_main, (x, y - 55), 0.6, (255, 255, 0), 2)
            put_outlined_text(annotated, label_sub1, (x, y - 30), 0.5, (0, 255, 255), 2)
            put_outlined_text(annotated, label_sub2, (x, y - 10), 0.4, (200, 200, 200), 1)

        self.debug_images = {"raw": raw_img, "current": curr, "reference": self.reference_image, "diff": cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), "mask": cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), "result": annotated}
        return ObjectDetectionResponse(objects=objs, count=len(objs), rectified_size_mm=(float(curr.shape[1]), float(curr.shape[0])))

    def get_reference_image(self) -> Optional[bytes]:
        if self.reference_image is None: return None
        _, buffer = cv2.imencode('.jpg', self.reference_image)
        return buffer.tobytes()

    def get_debug_image(self) -> bytes:
        """
        Generates a grid of the latest detection pipeline steps.
        """
        if not self.debug_images or "current" not in self.debug_images:
            # Generate a blank error image
            blank = np.zeros((480, 640, 3), dtype="uint8")
            cv2.putText(blank, "No debug data. Run detection first.", (50, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            _, buffer = cv2.imencode('.jpg', blank)
            return buffer.tobytes()

        # Get consistent size from the rectified images (400x400 usually)
        h, w = self.debug_images["current"].shape[:2]
        
        def get_img(key):
            if key not in self.debug_images:
                return np.zeros((h, w, 3), dtype="uint8")
            img = self.debug_images[key].copy()
            # Draw label
            cv2.putText(img, key.upper(), (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            return img

        # Create a grid: 2 rows
        # Row 1: Current, Reference, Diff
        # Row 2: Mask, Result, (Blank)
        row1 = np.hstack([get_img("current"), get_img("reference"), get_img("diff")])
        
        blank = np.zeros((h, w, 3), dtype="uint8")
        row2 = np.hstack([get_img("mask"), get_img("result"), blank])
        
        grid = np.vstack([row1, row2])
        
        _, buffer = cv2.imencode('.jpg', grid)
        return buffer.tobytes()

    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1], rect[3] = pts[np.argmin(diff)], pts[np.argmax(diff)]
        return rect

vision_service = VisionService()
