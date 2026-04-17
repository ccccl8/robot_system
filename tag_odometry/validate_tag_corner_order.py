import argparse
import itertools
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
    load_ground_truth,
)
from tag_odometry.tag_map import load_tag_pos
from tag_odometry.visual import camera_matrix, dist_coeffs


def evaluate_tag_permutation(
    tag_id: str,
    image_names: list[str],
    images: dict[str, str],
    tag_world_base: dict[str, np.ndarray],
    gt: dict[str, dict[str, float]],
) -> list[tuple[tuple[int, int, int, int], float, float, list[tuple[str, float, float, float]]]]:
    permutations = itertools.permutations(range(4))
    results = []

    for perm in permutations:
        tag_world = {key: value.copy() for key, value in tag_world_base.items()}
        tag_world[tag_id] = tag_world_base[tag_id][list(perm)].copy()

        total_tag_reproj = 0.0
        total_xy_err = 0.0
        per_image = []

        for name in image_names:
            image_path = images[name]
            pose = estimate_camera_pose_from_image(
                image_path,
                tag_world_coords=tag_world,
                obstacle_only=False,
            )
            detections = {str(item.tag_id): item for item in detect_apriltags(image_path)}
            if tag_id not in detections:
                per_image = []
                break

            rvec, _ = cv2.Rodrigues(pose.rotation_cw)
            projected, _ = cv2.projectPoints(
                tag_world[tag_id].astype(np.float32),
                rvec,
                pose.translation_cw,
                camera_matrix,
                dist_coeffs,
            )
            projected = projected.reshape(-1, 2)
            image_points = detections[tag_id].corners[APRILTAG_CORNER_ORDER].astype(np.float32)
            per_corner = np.linalg.norm(projected - image_points, axis=1)
            tag_reproj = float(per_corner.mean())

            gt_xy = np.array([gt[name[-1]]["x_cm"], gt[name[-1]]["y_cm"]], dtype=np.float64)
            xy_err = float(np.linalg.norm(pose.camera_position_world[:2] - gt_xy))

            total_tag_reproj += tag_reproj
            total_xy_err += xy_err
            per_image.append((name, tag_reproj, xy_err, pose.reprojection_error))

        if per_image:
            results.append((perm, total_tag_reproj, total_xy_err, per_image))

    results.sort(key=lambda item: (item[1], item[2]))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="穷举指定 AprilTag 的角点顺序并比较误差。")
    parser.add_argument(
        "--tag",
        dest="tags",
        action="append",
        help="待验证的 Tag ID，可重复传入多次；默认验证 55 和 60。",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        choices=["pos1", "pos2", "pos3"],
        help="所有 Tag 共用的图片列表；未指定时使用默认映射。",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=8,
        help="每个 Tag 输出前多少个候选排列，默认 8。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    images = load_demo_images(base_dir)
    tag_world_base = load_tag_pos()
    gt = load_ground_truth(os.path.join(base_dir, "gt.csv"))

    default_targets = {
        "55": ["pos1"],
        "60": ["pos2", "pos3"],
    }
    selected_tags = args.tags or list(default_targets.keys())
    targets = {}
    for tag_id in selected_tags:
        targets[tag_id] = args.images or default_targets.get(tag_id, list(images.keys()))

    for tag_id, image_names in targets.items():
        print(f"\n===== tag {tag_id} =====")
        results = evaluate_tag_permutation(tag_id, image_names, images, tag_world_base, gt)
        if not results:
            print("未得到有效结果，请检查 Tag 是否出现在指定图片中。")
            continue
        for perm, total_tag_reproj, total_xy_err, per_image in results[: args.topk]:
            print(
                f"perm={perm} total_tag_reproj={total_tag_reproj:.3f} "
                f"total_xy_err={total_xy_err:.3f}"
            )
            for name, tag_reproj, xy_err, overall_reproj in per_image:
                print(
                    f"  {name}: tag_reproj={tag_reproj:.3f} "
                    f"xy_err={xy_err:.3f} overall_reproj={overall_reproj:.3f}"
                )


if __name__ == "__main__":
    main()
