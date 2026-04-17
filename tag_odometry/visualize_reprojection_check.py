import os
import sys

import cv2
import numpy as np

if __package__ is None or __package__ == "":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    if script_dir in sys.path:
        sys.path.remove(script_dir)
    sys.path.insert(0, parent_dir)

from tag_odometry.apriltag_odometry import (
    APRILTAG_CORNER_ORDER,
    detect_apriltags,
    estimate_camera_pose_from_image,
    load_demo_images,
)
from tag_odometry.tag_map import load_tag_pos
from tag_odometry.visual import camera_matrix, dist_coeffs


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def draw_polygon(
    image: np.ndarray,
    corners: np.ndarray,
    color: tuple[int, int, int],
    label: str,
    anchor: tuple[int, int],
) -> None:
    pts = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    for idx, point in enumerate(np.round(corners).astype(np.int32)):
        pt = tuple(point.tolist())
        cv2.circle(image, pt, 4, color, -1)
        cv2.putText(
            image,
            str(idx),
            (pt[0] + 6, pt[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        label,
        anchor,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def project_tag(
    tag_world_corners: np.ndarray,
    rotation_cw: np.ndarray,
    translation_cw: np.ndarray,
) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(rotation_cw)
    projected, _ = cv2.projectPoints(
        tag_world_corners.astype(np.float32),
        rvec,
        translation_cw,
        camera_matrix,
        dist_coeffs,
    )
    return projected.reshape(-1, 2)


def annotate_image(
    image_path: str,
    output_path: str,
    focus_tag_ids: set[str],
    tag_world: dict[str, np.ndarray],
) -> None:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")

    pose = estimate_camera_pose_from_image(
        image_path,
        tag_world_coords=tag_world,
        obstacle_only=False,
    )
    detections = {str(d.tag_id): d for d in detect_apriltags(image_path)}

    canvas = image.copy()
    for tag_id in sorted(focus_tag_ids):
        if tag_id not in detections or tag_id not in tag_world:
            continue
        detection = detections[tag_id]
        detected_corners = detection.corners[APRILTAG_CORNER_ORDER]
        projected_corners = project_tag(tag_world[tag_id], pose.rotation_cw, pose.translation_cw)
        per_corner_error = np.linalg.norm(projected_corners - detected_corners, axis=1)

        center = tuple(np.round(detection.center).astype(int))
        draw_polygon(canvas, detected_corners, (40, 220, 80), f"det {tag_id}", (center[0] + 8, center[1] - 26))
        draw_polygon(canvas, projected_corners, (40, 80, 240), f"proj {tag_id}", (center[0] + 8, center[1] + 18))

        for det_pt, proj_pt in zip(detected_corners, projected_corners):
            pt_a = tuple(np.round(det_pt).astype(int))
            pt_b = tuple(np.round(proj_pt).astype(int))
            cv2.line(canvas, pt_a, pt_b, (0, 180, 255), 1, cv2.LINE_AA)

        summary = (
            f"Tag {tag_id}: mean={per_corner_error.mean():.2f}px "
            f"max={per_corner_error.max():.2f}px"
        )
        text_y = 30 + 28 * sorted(focus_tag_ids).index(tag_id)
        cv2.putText(
            canvas,
            summary,
            (20, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (30, 30, 30),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        f"camera = [{pose.camera_position_world[0]:.2f}, {pose.camera_position_world[1]:.2f}, {pose.camera_position_world[2]:.2f}] cm",
        (20, canvas.shape[0] - 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"overall reproj = {pose.reprojection_error:.3f}px",
        (20, canvas.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (30, 30, 30),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(output_path, canvas)


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "outputs")
    ensure_dir(output_dir)

    images = load_demo_images(base_dir)
    tag_world = load_tag_pos()
    focus_by_image = {
        "pos1": {"55"},
        "pos2": {"60"},
        "pos3": {"60"},
    }

    for name, image_path in images.items():
        output_path = os.path.join(output_dir, f"{name}_reprojection_check.jpg")
        annotate_image(
            image_path=image_path,
            output_path=output_path,
            focus_tag_ids=focus_by_image.get(name, set()),
            tag_world=tag_world,
        )
        print(f"已保存: {output_path}")


if __name__ == "__main__":
    main()
