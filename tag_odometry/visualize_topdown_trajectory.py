import argparse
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
    compute_relative_yaw_deg,
    compute_relative_pose,
    estimate_camera_pose_from_image,
    extract_camera_yaw_deg,
    load_demo_images,
    load_ground_truth,
)
from tag_odometry.tag_map import load_obstacle_rects, load_tag_pos


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制 AprilTag 俯视轨迹图。")
    parser.add_argument(
        "--obstacle-only",
        type=lambda value: str(value).lower() in {"1", "true", "yes", "y"},
        default=True,
        help="是否仅使用障碍物 Tag 1-36 进行定位，默认 true。",
    )
    return parser.parse_args()


def build_predicted_poses(base_dir: str, obstacle_only: bool = True):
    images = load_demo_images(base_dir)
    gt = load_ground_truth(os.path.join(base_dir, "gt.csv"))
    tag_world = load_tag_pos()

    pose1 = estimate_camera_pose_from_image(
        images["pos1"],
        tag_world_coords=tag_world,
        obstacle_only=obstacle_only,
    )
    pose2 = estimate_camera_pose_from_image(
        images["pos2"],
        tag_world_coords=tag_world,
        obstacle_only=obstacle_only,
    )
    pose3 = estimate_camera_pose_from_image(
        images["pos3"],
        tag_world_coords=tag_world,
        obstacle_only=obstacle_only,
    )

    rel_12 = compute_relative_pose(pose1, pose2)
    rel_23 = compute_relative_pose(pose2, pose3)

    yaw_1 = extract_camera_yaw_deg(pose1.rotation_wc)
    yaw_2 = extract_camera_yaw_deg(pose2.rotation_wc)
    yaw_3 = extract_camera_yaw_deg(pose3.rotation_wc)
    yaw_12 = compute_relative_yaw_deg(pose1.rotation_wc, pose2.rotation_wc)
    yaw_23 = compute_relative_yaw_deg(pose2.rotation_wc, pose3.rotation_wc)

    predicted = {
        "pos1": {
            "x_cm": gt["1"]["x_cm"],
            "y_cm": gt["1"]["y_cm"],
            "theta_deg": yaw_1,
        }
    }

    predicted["pos2"] = {
        "x_cm": predicted["pos1"]["x_cm"] + rel_12.delta_world[0],
        "y_cm": predicted["pos1"]["y_cm"] + rel_12.delta_world[1],
        "theta_deg": yaw_2,
    }

    predicted["pos3"] = {
        "x_cm": predicted["pos2"]["x_cm"] + rel_23.delta_world[0],
        "y_cm": predicted["pos2"]["y_cm"] + rel_23.delta_world[1],
        "theta_deg": yaw_3,
    }

    return gt, predicted, tag_world, {
        "pos1->pos2": rel_12,
        "pos2->pos3": rel_23,
        "abs_yaw": {"pos1": yaw_1, "pos2": yaw_2, "pos3": yaw_3},
        "delta_yaw": {"pos1->pos2": yaw_12, "pos2->pos3": yaw_23},
    }


def compute_tag_centers(tag_world: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {tag_id: corners[:, :2].mean(axis=0) for tag_id, corners in tag_world.items()}


def draw_dashed_line(
    canvas: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 18,
) -> None:
    start_pt = np.array(start, dtype=np.float64)
    end_pt = np.array(end, dtype=np.float64)
    vec = end_pt - start_pt
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return
    direction = vec / length
    for offset in np.arange(0.0, length, dash_length * 2):
        seg_start = start_pt + direction * offset
        seg_end = start_pt + direction * min(offset + dash_length, length)
        cv2.line(
            canvas,
            tuple(np.round(seg_start).astype(int)),
            tuple(np.round(seg_end).astype(int)),
            color,
            thickness,
            cv2.LINE_AA,
        )


def draw_dashed_rect(
    canvas: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1 = top_left
    x2, y2 = bottom_right
    draw_dashed_line(canvas, (x1, y1), (x2, y1), color, thickness)
    draw_dashed_line(canvas, (x2, y1), (x2, y2), color, thickness)
    draw_dashed_line(canvas, (x2, y2), (x1, y2), color, thickness)
    draw_dashed_line(canvas, (x1, y2), (x1, y1), color, thickness)


def draw_world_rect(
    canvas: np.ndarray,
    lower_right_xy: np.ndarray,
    upper_left_xy: np.ndarray,
    project,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    top_left = project(np.array([upper_left_xy[0], upper_left_xy[1]], dtype=np.float64))
    bottom_right = project(np.array([lower_right_xy[0], lower_right_xy[1]], dtype=np.float64))
    draw_dashed_rect(canvas, top_left, bottom_right, color, thickness)


def fill_world_rect(
    canvas: np.ndarray,
    lower_right_xy: np.ndarray,
    upper_left_xy: np.ndarray,
    project,
    color: tuple[int, int, int],
    alpha: float = 0.2,
) -> None:
    top_left = project(np.array([upper_left_xy[0], upper_left_xy[1]], dtype=np.float64))
    bottom_right = project(np.array([lower_right_xy[0], lower_right_xy[1]], dtype=np.float64))
    x1, y1 = top_left
    x2, y2 = bottom_right
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), color, -1)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, canvas)


def create_world_to_canvas(points_xy: list[np.ndarray], width: int = 2000, height: int = 1800, margin: int = 160):
    world_xs = [point[0] for point in points_xy]
    world_ys = [point[1] for point in points_xy]
    min_world_x, max_world_x = min(world_xs), max(world_xs)
    min_world_y, max_world_y = min(world_ys), max(world_ys)

    span_world_x = max(max_world_x - min_world_x, 1.0)
    span_world_y = max(max_world_y - min_world_y, 1.0)
    scale = min((width - 2 * margin) / span_world_y, (height - 2 * margin) / span_world_x)

    def project(point_xy: np.ndarray) -> tuple[int, int]:
        world_x = point_xy[0]
        world_y = point_xy[1]
        canvas_x = int(round(width - margin - (world_y - min_world_y) * scale))
        canvas_y = int(round(height - margin - (world_x - min_world_x) * scale))
        return canvas_x, canvas_y

    return project


def draw_arrow(canvas: np.ndarray, point_xy: np.ndarray, theta_deg: float, color: tuple[int, int, int], project) -> None:
    start = project(point_xy)
    length = 48
    theta_rad = np.radians(theta_deg)
    end_world = point_xy + np.array([np.cos(theta_rad), np.sin(theta_rad)]) * (length / 2.5)
    end = project(end_world)
    cv2.arrowedLine(canvas, start, end, color, 3, cv2.LINE_AA, tipLength=0.22)


def draw_pose_series(
    canvas: np.ndarray,
    poses: dict[str, dict[str, float]],
    color: tuple[int, int, int],
    label_prefix: str,
    project,
) -> None:
    ordered_names = ["pos1", "pos2", "pos3"]
    pts = []
    for name in ordered_names:
        pose = poses[name]
        point_xy = np.array([pose["x_cm"], pose["y_cm"]], dtype=np.float64)
        pts.append(project(point_xy))

    for start, end in zip(pts, pts[1:]):
        cv2.line(canvas, start, end, color, 2, cv2.LINE_AA)

    for name in ordered_names:
        pose = poses[name]
        point_xy = np.array([pose["x_cm"], pose["y_cm"]], dtype=np.float64)
        center = project(point_xy)
        cv2.circle(canvas, center, 7, color, -1)
        draw_arrow(canvas, point_xy, pose["theta_deg"], color, project)
        cv2.putText(
            canvas,
            f"{label_prefix}-{name}",
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_legend(canvas: np.ndarray) -> None:
    entries = [
        ((70, 110, 220), "Obstacle Tags 1-36"),
        ((160, 160, 160), "Ground Tags 37-61"),
        ((110, 110, 110), "Field Boundary"),
        ((50, 180, 255), "Ground Truth"),
        ((60, 200, 80), "AprilTag Prediction"),
    ]
    x = 30
    y = 30
    for color, text in entries:
        cv2.circle(canvas, (x, y), 7, color, -1)
        cv2.putText(canvas, text, (x + 18, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
        y += 28


def draw_axes(canvas: np.ndarray, project) -> None:
    origin = np.array([0.0, 0.0], dtype=np.float64)
    x_axis_end = np.array([60.0, 0.0], dtype=np.float64)
    y_axis_end = np.array([0.0, 60.0], dtype=np.float64)

    origin_pt = project(origin)
    x_end_pt = project(x_axis_end)
    y_end_pt = project(y_axis_end)

    cv2.arrowedLine(canvas, origin_pt, x_end_pt, (40, 40, 220), 4, cv2.LINE_AA, tipLength=0.18)
    cv2.arrowedLine(canvas, origin_pt, y_end_pt, (220, 90, 40), 4, cv2.LINE_AA, tipLength=0.18)
    cv2.putText(canvas, "+X", (x_end_pt[0] + 10, x_end_pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (40, 40, 220), 2, cv2.LINE_AA)
    cv2.putText(canvas, "+Y", (y_end_pt[0] + 10, y_end_pt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (220, 90, 40), 2, cv2.LINE_AA)
    cv2.putText(canvas, "(0,0)", (origin_pt[0] + 10, origin_pt[1] + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (50, 50, 50), 2, cv2.LINE_AA)


def main() -> None:
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "outputs")
    ensure_dir(output_dir)

    gt, predicted, tag_world, rel = build_predicted_poses(
        base_dir,
        obstacle_only=args.obstacle_only,
    )
    tag_centers = compute_tag_centers(tag_world)
    obstacle_rects = load_obstacle_rects()

    gt_poses = {
        "pos1": {"x_cm": gt["1"]["x_cm"], "y_cm": gt["1"]["y_cm"], "theta_deg": gt["1"]["theta_deg"]},
        "pos2": {"x_cm": gt["2"]["x_cm"], "y_cm": gt["2"]["y_cm"], "theta_deg": gt["2"]["theta_deg"]},
        "pos3": {"x_cm": gt["3"]["x_cm"], "y_cm": gt["3"]["y_cm"], "theta_deg": gt["3"]["theta_deg"]},
    }

    all_points = list(tag_centers.values())
    all_points.extend(np.array([pose["x_cm"], pose["y_cm"]], dtype=np.float64) for pose in gt_poses.values())
    all_points.extend(np.array([pose["x_cm"], pose["y_cm"]], dtype=np.float64) for pose in predicted.values())

    canvas = np.full((1800, 2000, 3), 250, dtype=np.uint8)
    project = create_world_to_canvas(all_points, width=canvas.shape[1], height=canvas.shape[0])

    boundary_top_left = project(np.array([300.0, 300.0], dtype=np.float64))
    boundary_bottom_right = project(np.array([0.0, 0.0], dtype=np.float64))
    draw_dashed_rect(canvas, boundary_top_left, boundary_bottom_right, (110, 110, 110), thickness=3)

    for obstacle in obstacle_rects.values():
        fill_world_rect(
            canvas,
            obstacle["lower_right"],
            obstacle["upper_left"],
            project,
            color=(160, 190, 245),
            alpha=0.22,
        )
        draw_world_rect(
            canvas,
            obstacle["lower_right"],
            obstacle["upper_left"],
            project,
            color=(70, 110, 220),
            thickness=2,
        )

    draw_axes(canvas, project)

    for tag_id, center_xy in sorted(tag_centers.items(), key=lambda item: int(item[0])):
        point = project(center_xy)
        tag_num = int(tag_id)
        color = (70, 110, 220) if 1 <= tag_num <= 36 else (160, 160, 160)
        cv2.circle(canvas, point, 4, color, -1)
        cv2.putText(
            canvas,
            tag_id,
            (point[0] + 4, point[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    draw_pose_series(canvas, gt_poses, (50, 180, 255), "GT", project)
    draw_pose_series(canvas, predicted, (60, 200, 80), "Pred", project)
    draw_legend(canvas)

    cv2.putText(
        canvas,
        (
            f"Pred dtheta: "
            f"12={rel['delta_yaw']['pos1->pos2']:.1f} deg, "
            f"23={rel['delta_yaw']['pos2->pos3']:.1f} deg"
        ),
        (30, canvas.shape[0] - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"obstacle_only={args.obstacle_only}",
        (30, canvas.shape[0] - 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        (
            f"Pred theta: "
            f"p1={rel['abs_yaw']['pos1']:.1f}, "
            f"p2={rel['abs_yaw']['pos2']:.1f}, "
            f"p3={rel['abs_yaw']['pos3']:.1f} deg"
        ),
        (30, canvas.shape[0] - 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )

    output_path = os.path.join(output_dir, "topdown_trajectory.jpg")
    cv2.imwrite(output_path, canvas)
    print(f"obstacle_only={args.obstacle_only}")
    print(f"俯视图已保存至: {output_path}")


if __name__ == "__main__":
    main()
