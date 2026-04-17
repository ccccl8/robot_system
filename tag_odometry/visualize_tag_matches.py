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

from tag_odometry.apriltag_odometry import TagDetection, detect_apriltags, load_demo_images


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def tag_color(tag_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tag_id)
    color = rng.integers(60, 255, size=3)
    return int(color[0]), int(color[1]), int(color[2])


def draw_tag_annotation(image: np.ndarray, detection: TagDetection) -> None:
    color = tag_color(detection.tag_id)
    corners = detection.corners.astype(np.int32).reshape(-1, 1, 2)
    center = tuple(np.round(detection.center).astype(int))
    cv2.polylines(image, [corners], isClosed=True, color=color, thickness=2)
    cv2.circle(image, center, 4, color, -1)
    cv2.putText(
        image,
        f"ID {detection.tag_id}",
        (center[0] + 6, center[1] - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


def annotate_single_image(image_path: str, output_path: str) -> list[TagDetection]:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    detections = detect_apriltags(image_path)
    for detection in detections:
        draw_tag_annotation(image, detection)
    cv2.imwrite(output_path, image)
    return detections


def draw_pair_matches(
    image_a_path: str,
    image_b_path: str,
    detections_a: list[TagDetection],
    detections_b: list[TagDetection],
    output_path: str,
) -> None:
    image_a = cv2.imread(image_a_path)
    image_b = cv2.imread(image_b_path)
    if image_a is None or image_b is None:
        raise ValueError("无法读取配对图像。")

    for detection in detections_a:
        draw_tag_annotation(image_a, detection)
    for detection in detections_b:
        draw_tag_annotation(image_b, detection)

    height = max(image_a.shape[0], image_b.shape[0])
    width = image_a.shape[1] + image_b.shape[1]
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    canvas[: image_a.shape[0], : image_a.shape[1]] = image_a
    canvas[: image_b.shape[0], image_a.shape[1] :] = image_b

    map_a = {d.tag_id: d for d in detections_a}
    map_b = {d.tag_id: d for d in detections_b}
    common_ids = sorted(set(map_a) & set(map_b))

    for tag_id in common_ids:
        det_a = map_a[tag_id]
        det_b = map_b[tag_id]
        color = tag_color(tag_id)
        pt_a = tuple(np.round(det_a.center).astype(int))
        pt_b_local = np.round(det_b.center).astype(int)
        pt_b = (int(pt_b_local[0] + image_a.shape[1]), int(pt_b_local[1]))
        cv2.line(canvas, pt_a, pt_b, color, 2, cv2.LINE_AA)

    title = f"Matched Tags: {', '.join(str(tag_id) for tag_id in common_ids) if common_ids else 'None'}"
    cv2.putText(
        canvas,
        title,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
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
    detections_by_name = {}

    for name, image_path in images.items():
        output_path = os.path.join(output_dir, f"{name}_tags.jpg")
        detections_by_name[name] = annotate_single_image(image_path, output_path)

    for name_a, name_b in [("pos1", "pos2"), ("pos2", "pos3"), ("pos1", "pos3")]:
        output_path = os.path.join(output_dir, f"{name_a}_{name_b}_tag_matches.jpg")
        draw_pair_matches(
            images[name_a],
            images[name_b],
            detections_by_name[name_a],
            detections_by_name[name_b],
            output_path,
        )
        common_ids = sorted(
            set(d.tag_id for d in detections_by_name[name_a])
            & set(d.tag_id for d in detections_by_name[name_b])
        )
        print(f"{name_a} -> {name_b}: 共有 Tag {common_ids}")

    print(f"可视化结果已保存至: {output_dir}")


if __name__ == "__main__":
    main()
