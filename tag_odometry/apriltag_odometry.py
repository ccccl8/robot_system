import csv
import importlib.util
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

if __package__ is None or __package__ == "":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    if script_dir in sys.path:
        sys.path.remove(script_dir)
    sys.path.insert(0, parent_dir)

from tag_odometry.tag_map import load_tag_pos
from tag_odometry.visual import camera_matrix, dist_coeffs

APRILTAG_CORNER_ORDER = np.array([2, 3, 0, 1], dtype=np.int32)


@dataclass(frozen=True)
class TagDetection:
    tag_id: int
    corners: np.ndarray
    center: np.ndarray
    hamming: int
    decision_margin: float | None = None


@dataclass(frozen=True)
class CameraPoseEstimate:
    image_path: str
    tag_ids: list[str]
    image_points: int
    rotation_cw: np.ndarray
    translation_cw: np.ndarray
    rotation_wc: np.ndarray
    camera_position_world: np.ndarray
    reprojection_error: float


@dataclass(frozen=True)
class RelativePoseEstimate:
    from_image: str
    to_image: str
    used_tags_from: list[str]
    used_tags_to: list[str]
    rotation_c1_to_c2: np.ndarray
    translation_c2_in_c1: np.ndarray
    delta_world: np.ndarray
    camera1_world: np.ndarray
    camera2_world: np.ndarray


def extract_camera_yaw_deg(rotation_wc: np.ndarray) -> float:
    # rotation_wc[:, 2] is the camera forward axis in world coordinates.
    # Navigation uses the world x-y plane, with 0 deg along +x and 90 deg along +y.
    forward_world = rotation_wc[:, 2]
    return float(np.degrees(np.arctan2(forward_world[1], forward_world[0])))


def compute_relative_yaw_deg(rotation_wc_from: np.ndarray, rotation_wc_to: np.ndarray) -> float:
    yaw_from = extract_camera_yaw_deg(rotation_wc_from)
    yaw_to = extract_camera_yaw_deg(rotation_wc_to)
    return float((yaw_to - yaw_from + 180.0) % 360.0 - 180.0)


def resolve_image_path(base_dir: str, stem: str) -> str:
    for ext in (".png", ".jpg", ".jpeg"):
        candidate = os.path.join(base_dir, f"{stem}{ext}")
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"未找到图像: {stem}.png/.jpg/.jpeg")


def load_ground_truth(csv_path: str) -> dict[str, dict[str, float]]:
    gt = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pos_id = str(row["pos_id"]).strip()
            gt[pos_id] = {
                "x_cm": float(row[" x(cm)"].strip() if " x(cm)" in row else row["x(cm)"].strip()),
                "y_cm": float(row[" y(cm)"].strip() if " y(cm)" in row else row["y(cm)"].strip()),
                "theta_deg": float(
                    row[" theta(degree)"].strip()
                    if " theta(degree)" in row
                    else row["theta(degree)"].strip()
                ),
            }
    return gt


def detect_apriltags(image_path: str, scales: tuple[int, ...] = (2, 1)) -> list[TagDetection]:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")

    best_detections: dict[int, TagDetection] = {}
    gray_original = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    apriltag_spec = importlib.util.find_spec("apriltag")
    use_python_apriltag = apriltag_spec is not None and apriltag_spec.origin is not None

    python_detector = None
    aruco_detector = None
    if use_python_apriltag:
        import apriltag  # type: ignore

        python_detector = apriltag.Detector(apriltag.DetectorOptions(families="tag36h11"))
    else:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        parameters = cv2.aruco.DetectorParameters()
        aruco_detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    for scale in scales:
        if scale == 1:
            gray = gray_original
        else:
            gray = cv2.resize(
                gray_original,
                (gray_original.shape[1] * scale, gray_original.shape[0] * scale),
                interpolation=cv2.INTER_LINEAR,
            )
        if python_detector is not None:
            raw_results = python_detector.detect(gray)
            for result in raw_results:
                corners = result.corners.astype(np.float64) / scale
                center = result.center.astype(np.float64) / scale
                detection = TagDetection(
                    tag_id=int(result.tag_id),
                    corners=corners,
                    center=center,
                    hamming=int(getattr(result, "hamming", 0)),
                    decision_margin=float(getattr(result, "decision_margin", 0.0)),
                )
                existing = best_detections.get(detection.tag_id)
                if existing is None or (detection.decision_margin or 0.0) > (existing.decision_margin or 0.0):
                    best_detections[detection.tag_id] = detection
        else:
            corners_list, ids, _ = aruco_detector.detectMarkers(gray)
            if ids is None:
                continue
            for tag_corners, tag_id in zip(corners_list, ids.flatten()):
                corners = tag_corners.reshape(4, 2).astype(np.float64) / scale
                center = np.mean(corners, axis=0)
                detection = TagDetection(
                    tag_id=int(tag_id),
                    corners=corners,
                    center=center,
                    hamming=0,
                    decision_margin=None,
                )
                best_detections[detection.tag_id] = detection

    return sorted(best_detections.values(), key=lambda item: item.tag_id)


def build_correspondences(
    detections: list[TagDetection],
    tag_world_coords: dict[str, np.ndarray],
    obstacle_only: bool = True,
):
    object_points = []
    image_points = []
    used_tag_ids = []

    for detection in detections:
        tag_id = str(detection.tag_id)
        if tag_id not in tag_world_coords:
            continue
        if obstacle_only and not (1 <= detection.tag_id <= 36):
            continue
        object_points.append(tag_world_coords[tag_id])
        image_points.append(detection.corners[APRILTAG_CORNER_ORDER].astype(np.float32))
        used_tag_ids.append(tag_id)

    if not object_points:
        raise RuntimeError("未找到可用于 PnP 的已知 Tag。")

    object_points = np.concatenate(object_points, axis=0).astype(np.float32)
    image_points = np.concatenate(image_points, axis=0).astype(np.float32)
    return object_points, image_points, used_tag_ids


def compute_mean_reprojection_error(
    object_points: np.ndarray,
    image_points: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> float:
    projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
    projected = projected.reshape(-1, 2)
    return float(np.mean(np.linalg.norm(projected - image_points, axis=1)))


def estimate_camera_pose_from_image(
    image_path: str,
    tag_world_coords: dict[str, np.ndarray] | None = None,
    obstacle_only: bool = True,
) -> CameraPoseEstimate:
    tag_world_coords = tag_world_coords or load_tag_pos()
    detections = detect_apriltags(image_path)
    try:
        object_points, image_points, used_tag_ids = build_correspondences(
            detections,
            tag_world_coords,
            obstacle_only=obstacle_only,
        )
    except RuntimeError:
        object_points, image_points, used_tag_ids = build_correspondences(
            detections,
            tag_world_coords,
            obstacle_only=False,
        )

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
            raise RuntimeError(f"solvePnP 失败: {image_path}")
        inliers = None

    if inliers is not None and len(inliers) >= 4:
        inlier_object_points = object_points[inliers.ravel()]
        inlier_image_points = image_points[inliers.ravel()]
        success, rvec, tvec = cv2.solvePnP(
            inlier_object_points,
            inlier_image_points,
            camera_matrix,
            dist_coeffs,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            raise RuntimeError(f"solvePnP refine 失败: {image_path}")
        reprojection_error = compute_mean_reprojection_error(
            inlier_object_points,
            inlier_image_points,
            rvec,
            tvec,
        )
        point_count = len(inlier_object_points)
    else:
        reprojection_error = compute_mean_reprojection_error(
            object_points,
            image_points,
            rvec,
            tvec,
        )
        point_count = len(object_points)

    rotation_cw, _ = cv2.Rodrigues(rvec)
    rotation_wc = rotation_cw.T
    camera_position_world = (-rotation_wc @ tvec).reshape(3)

    return CameraPoseEstimate(
        image_path=image_path,
        tag_ids=used_tag_ids,
        image_points=point_count,
        rotation_cw=rotation_cw,
        translation_cw=tvec.reshape(3, 1),
        rotation_wc=rotation_wc,
        camera_position_world=camera_position_world,
        reprojection_error=reprojection_error,
    )


def compute_relative_pose(pose1: CameraPoseEstimate, pose2: CameraPoseEstimate) -> RelativePoseEstimate:
    delta_world = pose2.camera_position_world - pose1.camera_position_world
    translation_c2_in_c1 = pose1.rotation_cw @ delta_world.reshape(3, 1)
    rotation_c1_to_c2 = pose2.rotation_cw @ pose1.rotation_wc

    return RelativePoseEstimate(
        from_image=pose1.image_path,
        to_image=pose2.image_path,
        used_tags_from=pose1.tag_ids,
        used_tags_to=pose2.tag_ids,
        rotation_c1_to_c2=rotation_c1_to_c2,
        translation_c2_in_c1=translation_c2_in_c1.reshape(3),
        delta_world=delta_world,
        camera1_world=pose1.camera_position_world,
        camera2_world=pose2.camera_position_world,
    )


def gt_delta(gt: dict[str, dict[str, float]], start_id: str, end_id: str) -> np.ndarray:
    start = gt[start_id]
    end = gt[end_id]
    return np.array(
        [
            end["x_cm"] - start["x_cm"],
            end["y_cm"] - start["y_cm"],
            0.0,
        ],
        dtype=np.float64,
    )


def load_demo_images(base_dir: str) -> dict[str, str]:
    return {
        "pos1": resolve_image_path(base_dir, "pos1"),
        "pos2": resolve_image_path(base_dir, "pos2"),
        "pos3": resolve_image_path(base_dir, "pos3"),
    }


def print_pose_summary(label: str, pose: CameraPoseEstimate) -> None:
    print(f"\n[{label}]")
    print(f"图像: {pose.image_path}")
    print(f"使用 Tag 数量: {len(set(pose.tag_ids))}, 参与点数: {pose.image_points}")
    print(f"Tag IDs: {', '.join(sorted(set(pose.tag_ids), key=int))}")
    print(
        f"相机世界坐标: "
        f"[{pose.camera_position_world[0]:.2f}, {pose.camera_position_world[1]:.2f}, {pose.camera_position_world[2]:.2f}] cm"
    )
    print(f"平均重投影误差: {pose.reprojection_error:.3f} px")


def print_relative_summary(
    name_a: str,
    name_b: str,
    relative_pose: RelativePoseEstimate,
    gt: dict[str, dict[str, float]] | None = None,
) -> None:
    print(f"\n{'=' * 60}")
    print(f"相对位姿: {name_a} -> {name_b}")
    print(f"{'=' * 60}")
    print(
        f"世界坐标位移估计: "
        f"[{relative_pose.delta_world[0]:.2f}, {relative_pose.delta_world[1]:.2f}, {relative_pose.delta_world[2]:.2f}] cm"
    )
    print(
        f"相机1坐标系下位移估计: "
        f"[{relative_pose.translation_c2_in_c1[0]:.2f}, {relative_pose.translation_c2_in_c1[1]:.2f}, {relative_pose.translation_c2_in_c1[2]:.2f}] cm"
    )
    print(f"旋转矩阵 R(c1->c2):\n{relative_pose.rotation_c1_to_c2}")
    if gt is not None:
        delta = gt_delta(gt, name_a[-1], name_b[-1])
        error = float(np.linalg.norm(relative_pose.delta_world[:2] - delta[:2]))
        print(f"GT 世界位移: [{delta[0]:.2f}, {delta[1]:.2f}, {delta[2]:.2f}] cm")
        print(f"世界平移误差: {error:.2f} cm")


def run_demo(base_dir: str) -> None:
    tag_world_coords = load_tag_pos()
    gt = load_ground_truth(os.path.join(base_dir, "gt.csv"))

    images = {
        "pos1": resolve_image_path(base_dir, "pos1"),
        "pos2": resolve_image_path(base_dir, "pos2"),
        "pos3": resolve_image_path(base_dir, "pos3"),
    }

    poses = {}
    for name, image_path in images.items():
        poses[name] = estimate_camera_pose_from_image(image_path, tag_world_coords=tag_world_coords)
        print_pose_summary(name, poses[name])

    pair_names = [("pos1", "pos2"), ("pos2", "pos3"), ("pos1", "pos3")]
    for name_a, name_b in pair_names:
        relative_pose = compute_relative_pose(poses[name_a], poses[name_b])
        print_relative_summary(name_a, name_b, relative_pose, gt=gt)


if __name__ == "__main__":
    run_demo(os.path.dirname(os.path.abspath(__file__)))
