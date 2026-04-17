import copy

import numpy as np

from system_2.host.environment import FieldEnvironment
from tag_odometry.tag_map import load_obstacle_tag_navigation_specs


def resolve_goal_request(
    goal: dict,
    environment: FieldEnvironment,
    approach_distance_cm: float = 28.0,
) -> dict:
    if "target" in goal:
        resolved_goal = copy.deepcopy(goal)
        resolved_goal.setdefault("mode", "point_goal")
        target = resolved_goal.setdefault("target", {})
        if "final_wait_point" not in target:
            target["final_wait_point"] = _build_final_wait_point(target, environment)
        return resolved_goal

    tag_id = goal.get("tag_id") or goal.get("target_tag_id")
    if tag_id is None:
        raise KeyError("target")

    navigation_specs = load_obstacle_tag_navigation_specs()
    tag_id_str = str(tag_id)
    if tag_id_str not in navigation_specs:
        raise KeyError(f"unsupported obstacle tag id: {tag_id}")

    spec = navigation_specs[tag_id_str]
    tag_center_xy = np.asarray(spec["tag_center_xy"], dtype=np.float64)
    outward_normal_xy = np.asarray(spec["outward_normal_xy"], dtype=np.float64)
    desired_yaw_deg = float(spec["desired_yaw_deg"])

    target_xy = _find_accessible_target_point(
        environment,
        tag_center_xy=tag_center_xy,
        outward_normal_xy=outward_normal_xy,
        base_distance_cm=approach_distance_cm,
    )
    return {
        "goal_id": goal.get("goal_id", f"tag-goal-{tag_id_str}"),
        "mode": "tag_goal",
        "target_tag_id": int(tag_id),
        "target": {
            "x": float(target_xy[0]),
            "y": float(target_xy[1]),
            "target_tag_id": int(tag_id),
            "desired_yaw_deg": desired_yaw_deg,
            "tag_center_x": float(tag_center_xy[0]),
            "tag_center_y": float(tag_center_xy[1]),
            "approach_checkpoints": environment.tag_navigation_checkpoints.get(tag_id_str, [])[:1],
            "final_wait_point": _build_final_wait_point(
                {
                    "x": float(target_xy[0]),
                    "y": float(target_xy[1]),
                    "desired_yaw_deg": desired_yaw_deg,
                    "approach_checkpoints": environment.tag_navigation_checkpoints.get(tag_id_str, [])[:1],
                },
                environment,
            ),
        },
    }


def _find_accessible_target_point(
    environment: FieldEnvironment,
    tag_center_xy: np.ndarray,
    outward_normal_xy: np.ndarray,
    base_distance_cm: float,
) -> np.ndarray:
    candidate_distances = [base_distance_cm, base_distance_cm + 5.0, base_distance_cm + 10.0, base_distance_cm + 15.0]
    last_candidate = tag_center_xy + outward_normal_xy * candidate_distances[-1]
    for distance_cm in candidate_distances:
        candidate = tag_center_xy + outward_normal_xy * distance_cm
        if not environment.is_collision(float(candidate[0]), float(candidate[1]), robot_radius=20.0):
            return candidate
        last_candidate = candidate
    return last_candidate


def _build_final_wait_point(target: dict, environment: FieldEnvironment) -> dict | None:
    approach_points = target.get("approach_checkpoints") or []
    if approach_points:
        point = approach_points[0]
        return {
            "x": float(point["x"]),
            "y": float(point["y"]),
            "kind": "final_wait_point",
        }

    desired_yaw_deg = target.get("desired_yaw_deg")
    if desired_yaw_deg is None:
        return None

    yaw_rad = np.deg2rad(float(desired_yaw_deg))
    heading = np.asarray([np.cos(yaw_rad), np.sin(yaw_rad)], dtype=np.float64)
    left_normal = np.asarray([-heading[1], heading[0]], dtype=np.float64)
    right_normal = -left_normal
    goal_xy = np.asarray([float(target["x"]), float(target["y"])], dtype=np.float64)
    candidate_directions = (
        -heading,
        left_normal,
        right_normal,
        heading,
    )
    for distance_cm in (20.0, 24.0, 28.0, 32.0):
        for direction in candidate_directions:
            wait_xy = goal_xy + direction * distance_cm
            wait_x = float(wait_xy[0])
            wait_y = float(wait_xy[1])
            if environment.is_collision(wait_x, wait_y, robot_radius=20.0):
                continue
            if not environment.is_segment_collision_free(
                (wait_x, wait_y),
                (float(target["x"]), float(target["y"])),
                robot_radius=20.0,
            ):
                continue
            return {
                "x": wait_x,
                "y": wait_y,
                "kind": "final_wait_point",
            }
    return None
