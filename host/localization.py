import base64
import os
import tempfile
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from tag_odometry.apriltag_odometry import (
    TagDetection,
    build_correspondences,
    compute_mean_reprojection_error,
    detect_apriltags,
    extract_camera_yaw_deg,
)
from tag_odometry.tag_map import load_tag_pos
from tag_odometry.visual import camera_matrix, dist_coeffs


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    z: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    frame: str
    valid: bool


@dataclass(frozen=True)
class LocalizationResult:
    pose: Pose
    camera_pose: Pose
    tag_ids: list[int]
    tag_observations: list[dict]
    tag_count: int
    point_count: int
    reprojection_error: float
    source: str
    reason: str
    image_width: int
    image_height: int

    def to_dict(self) -> dict:
        return asdict(self)


def decode_base64_image(image_base64: str) -> np.ndarray:
    payload = image_base64.split(",", 1)[-1]
    img_bytes = base64.b64decode(payload)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("image decode failed")
    return image


class AprilTagLocalizationService:
    def __init__(
        self,
        max_reprojection_error: float = 5.0,
        field_bounds: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 300.0), (0.0, 300.0)),
        super_res_scale: int = 2,
    ):
        self.tag_world_coords = load_tag_pos()
        self.max_reprojection_error = max_reprojection_error
        self.field_x_range, self.field_y_range = field_bounds
        self.super_res_scale = super_res_scale

    def localize_base64(
        self,
        image_base64: str,
        obstacle_only: bool = True,
        super_image_path: str | None = None,
    ) -> LocalizationResult:
        image = decode_base64_image(image_base64)
        return self.localize_image(
            image,
            obstacle_only=obstacle_only,
            super_image_path=super_image_path,
        )

    def localize_image(
        self,
        image: np.ndarray,
        obstacle_only: bool = True,
        super_image_path: str | None = None,
    ) -> LocalizationResult:
        image_height, image_width = image.shape[:2]
        detections = self._detect_tags(
            image,
            super_res_scale=self.super_res_scale,
            super_image_path=super_image_path,
        )
        if not detections:
            return self._invalid_result("no_valid_tags", image_width=image_width, image_height=image_height)

        if obstacle_only:
            try:
                object_points, image_points, used_tag_ids = build_correspondences(
                    detections,
                    self.tag_world_coords,
                    obstacle_only=True,
                )
            except RuntimeError:
                try:
                    object_points, image_points, used_tag_ids = build_correspondences(
                        detections,
                        self.tag_world_coords,
                        obstacle_only=False,
                    )
                except RuntimeError:
                    return self._invalid_result("no_mapped_tags", image_width=image_width, image_height=image_height)
        else:
            try:
                object_points, image_points, used_tag_ids = build_correspondences(
                    detections,
                    self.tag_world_coords,
                    obstacle_only=False,
                )
            except RuntimeError:
                return self._invalid_result("no_mapped_tags", image_width=image_width, image_height=image_height)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            object_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
            reprojectionError=8.0,
            confidence=0.999,
            iterationsCount=500,
        )
        if not success:
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                return self._invalid_result("solvepnp_failed", image_width=image_width, image_height=image_height)
            inliers = None

        if inliers is not None and len(inliers) >= 4:
            inlier_idx = inliers.ravel()
            object_points = object_points[inlier_idx]
            image_points = image_points[inlier_idx]
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                image_points,
                camera_matrix,
                dist_coeffs,
                rvec=rvec,
                tvec=tvec,
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                return self._invalid_result("solvepnp_refine_failed", image_width=image_width, image_height=image_height)

        reprojection_error = compute_mean_reprojection_error(
            object_points,
            image_points,
            rvec,
            tvec,
        )
        rotation_cw, _ = cv2.Rodrigues(rvec)
        rotation_wc = rotation_cw.T
        camera_position_world = (-rotation_wc @ tvec).reshape(3)
        yaw_deg = extract_camera_yaw_deg(rotation_wc)

        valid, reason = self._validate_pose(camera_position_world, reprojection_error, len(used_tag_ids), len(object_points))
        pose = Pose(
            x=float(camera_position_world[0]),
            y=float(camera_position_world[1]),
            z=float(camera_position_world[2]),
            yaw_deg=float(yaw_deg),
            pitch_deg=0.0,
            roll_deg=0.0,
            frame="world",
            valid=valid,
        )
        tag_observations = self._build_tag_observations(detections)
        return LocalizationResult(
            pose=pose,
            camera_pose=pose,
            tag_ids=[int(tag_id) for tag_id in used_tag_ids],
            tag_observations=tag_observations,
            tag_count=len(used_tag_ids),
            point_count=int(len(object_points)),
            reprojection_error=float(reprojection_error),
            source="apriltag_pnp",
            reason=reason,
            image_width=int(image_width),
            image_height=int(image_height),
        )

    @staticmethod
    def _build_tag_observations(detections: list[TagDetection]) -> list[dict]:
        observations = []
        for detection in detections:
            min_xy = np.min(detection.corners, axis=0)
            max_xy = np.max(detection.corners, axis=0)
            observations.append(
                {
                    "tag_id": int(detection.tag_id),
                    "center_x": float(detection.center[0]),
                    "center_y": float(detection.center[1]),
                    "min_x": float(min_xy[0]),
                    "min_y": float(min_xy[1]),
                    "max_x": float(max_xy[0]),
                    "max_y": float(max_xy[1]),
                    "decision_margin": float(detection.decision_margin or 0.0),
                }
            )
        return observations

    def _detect_tags(
        self,
        image: np.ndarray,
        super_res_scale: int,
        super_image_path: str | None = None,
    ):
        h, w = image.shape[:2]
        if super_res_scale > 1:
            detect_image = cv2.resize(
                image,
                (w * super_res_scale, h * super_res_scale),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            detect_image = image
        if super_image_path is not None:
            os.makedirs(os.path.dirname(super_image_path), exist_ok=True)
            if not cv2.imwrite(super_image_path, detect_image):
                raise ValueError("super image save failed")
        fd, temp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        try:
            if not cv2.imwrite(temp_path, detect_image):
                raise ValueError("image temp write failed")
            detections = detect_apriltags(temp_path)
            if super_res_scale <= 1:
                return detections
            adjusted = []
            for detection in detections:
                adjusted.append(
                    TagDetection(
                        tag_id=detection.tag_id,
                        corners=detection.corners / super_res_scale,
                        center=detection.center / super_res_scale,
                        hamming=detection.hamming,
                        decision_margin=detection.decision_margin,
                    )
                )
            return adjusted
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    def _validate_pose(
        self,
        camera_position_world: np.ndarray,
        reprojection_error: float,
        tag_count: int,
        point_count: int,
    ) -> tuple[bool, str]:
        if tag_count < 1:
            return False, "insufficient_tags"
        if point_count < 4:
            return False, "insufficient_points"
        if reprojection_error < 0 or reprojection_error > self.max_reprojection_error:
            return False, "reprojection_error_too_large"
        x, y = camera_position_world[0], camera_position_world[1]
        if not (self.field_x_range[0] <= x <= self.field_x_range[1]):
            return False, "x_out_of_bounds"
        if not (self.field_y_range[0] <= y <= self.field_y_range[1]):
            return False, "y_out_of_bounds"
        return True, "ok"

    def _invalid_result(self, reason: str, image_width: int = 0, image_height: int = 0) -> LocalizationResult:
        invalid_pose = Pose(
            x=0.0,
            y=0.0,
            z=0.0,
            yaw_deg=0.0,
            pitch_deg=0.0,
            roll_deg=0.0,
            frame="world",
            valid=False,
        )
        return LocalizationResult(
            pose=invalid_pose,
            camera_pose=invalid_pose,
            tag_ids=[],
            tag_observations=[],
            tag_count=0,
            point_count=0,
            reprojection_error=-1.0,
            source="apriltag_pnp",
            reason=reason,
            image_width=int(image_width),
            image_height=int(image_height),
        )
