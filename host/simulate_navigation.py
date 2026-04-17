from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ is None or __package__ == "":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(script_dir))
    if script_dir in sys.path:
        sys.path.remove(script_dir)
    sys.path.insert(0, parent_dir)

from system_2.global_config import command_head_yaw_deg, command_linear_distance_cm, command_turn_delta_deg
from system_2.host.goal_resolver import resolve_goal_request
from system_2.host.navigation import NavigationService
from system_2.host.route_graph import build_core_route_graph
from system_2.host.simulation import SimMotionConfig, SimRobotState, SimulatedRobot
from tag_odometry.tag_map import load_obstacle_rects


class NullLogger:
    def log(self, event_type: str, payload: dict) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate system_2 host navigation without robot/image pipeline")
    parser.add_argument("--start-x", type=float, required=True)
    parser.add_argument("--start-y", type=float, required=True)
    parser.add_argument("--start-yaw", type=float, required=True)
    parser.add_argument("--goal-x", type=float, default=None)
    parser.add_argument("--goal-y", type=float, default=None)
    parser.add_argument("--goal-tag", type=int, default=None)
    parser.add_argument("--robot-id", default="sim_robot_1")
    parser.add_argument("--goal-id", default="sim-goal-0001")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--enable-fast-forward", action="store_true")
    parser.add_argument("--output-dir", default=os.path.join("system_2", "logs", "sim_latest"))
    parser.add_argument("--forward-medium-cm", type=float, default=command_linear_distance_cm("forward_medium"))
    parser.add_argument("--forward-large-cm", type=float, default=command_linear_distance_cm("forward_large"))
    parser.add_argument("--forward-fast-cm", type=float, default=command_linear_distance_cm("forward_fast"))
    parser.add_argument("--backward-medium-cm", type=float, default=abs(command_linear_distance_cm("backward_medium")))
    parser.add_argument("--turn-large-deg", type=float, default=abs(command_turn_delta_deg("turn_left_large")))
    parser.add_argument("--head-turn-deg", type=float, default=abs(command_head_yaw_deg("head_turn_left")))
    parser.add_argument("--robot-radius-cm", type=float, default=16.0)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=480)
    parser.add_argument("--tag-max-distance-cm", type=float, default=140.0)
    parser.add_argument("--tag-fov-deg", type=float, default=120.0)
    parser.add_argument("--tag-preferred-distance-cm", type=float, default=90.0)
    parser.add_argument("--min-detection-quality", type=float, default=0.12)
    parser.add_argument("--base-dropout-prob", type=float, default=0.0)
    parser.add_argument("--quality-dropout-scale", type=float, default=0.35)
    parser.add_argument("--position-noise-std-cm", type=float, default=1.2)
    parser.add_argument("--yaw-noise-std-deg", type=float, default=4.0)
    parser.add_argument("--max-visible-tags", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_motion_config(args: argparse.Namespace) -> SimMotionConfig:
    return SimMotionConfig(
        forward_medium_cm=args.forward_medium_cm,
        forward_large_cm=args.forward_large_cm,
        forward_fast_cm=args.forward_fast_cm,
        backward_medium_cm=args.backward_medium_cm,
        turn_large_deg=args.turn_large_deg,
        head_turn_deg=args.head_turn_deg,
        robot_radius_cm=args.robot_radius_cm,
        image_width=args.image_width,
        image_height=args.image_height,
        tag_max_distance_cm=args.tag_max_distance_cm,
        tag_fov_deg=args.tag_fov_deg,
        tag_preferred_distance_cm=args.tag_preferred_distance_cm,
        min_detection_quality=args.min_detection_quality,
        base_dropout_prob=args.base_dropout_prob,
        quality_dropout_scale=args.quality_dropout_scale,
        position_noise_std_cm=args.position_noise_std_cm,
        yaw_noise_std_deg=args.yaw_noise_std_deg,
        max_visible_tags=args.max_visible_tags,
    )


def build_goal_payload(args: argparse.Namespace, navigation_service: NavigationService) -> dict:
    if args.goal_tag is not None:
        goal_request = {
            "goal_id": args.goal_id,
            "tag_id": int(args.goal_tag),
            "mode": "tag_goal",
        }
    else:
        if args.goal_x is None or args.goal_y is None:
            raise ValueError("point goal requires --goal-x and --goal-y")
        goal_request = {
            "goal_id": args.goal_id,
            "target": {"x": float(args.goal_x), "y": float(args.goal_y)},
            "mode": "single_goal",
        }
    return resolve_goal_request(goal_request, navigation_service.environment)


def run_simulation(args: argparse.Namespace) -> dict:
    navigation_service = NavigationService(
        logger=NullLogger(),
        enable_fast_forward=args.enable_fast_forward,
    )
    goal_payload = build_goal_payload(args, navigation_service)
    navigation_service.set_goal(args.robot_id, goal_payload)

    motion = build_motion_config(args)
    robot = SimulatedRobot(
        environment=navigation_service.environment,
        initial_state=SimRobotState(
            x=float(args.start_x),
            y=float(args.start_y),
            body_yaw_deg=float(args.start_yaw),
            head_yaw_offset_deg=0.0,
            z=motion.pose_z_cm,
        ),
        motion=motion,
        seed=args.seed,
    )

    steps = []
    last_action = None
    goal_reached = False
    stop_reason = "max_steps_exceeded"

    for step_index in range(args.max_steps):
        true_state_before = robot.state
        localization = robot.get_localization()
        result = navigation_service.tick(
            robot_id=args.robot_id,
            localization=localization,
            last_action=last_action,
            image_label=f"sim_{step_index:03d}",
            image_path=None,
            received_image_path=None,
            request_meta={"source": "simulation", "step_index": step_index},
        )
        command = result["next_action"]
        action_result = robot.apply_command(command)
        steps.append(
            {
                "step_index": step_index,
                "true_state_before": action_result.state_before.to_dict(),
                "input_localization": localization,
                "navigation_result": result,
                "action_result": action_result.to_dict(),
                "true_state_after": action_result.state_after.to_dict(),
            }
        )
        last_action = {
            "command_id": action_result.command_id,
            "command": action_result.command,
            "status": action_result.status,
            "error": action_result.error,
        }
        goal_reached = bool(result.get("goal_reached"))
        if goal_reached:
            stop_reason = "goal_reached"
            break
        if action_result.status in {"failed", "rejected"} and action_result.error == "simulated_collision":
            stop_reason = "simulated_collision"

    return {
        "robot_id": args.robot_id,
        "goal": goal_payload,
        "motion": motion.to_dict(),
        "seed": args.seed,
        "start_state": SimRobotState(
            x=float(args.start_x),
            y=float(args.start_y),
            body_yaw_deg=float(args.start_yaw),
            head_yaw_offset_deg=0.0,
            z=motion.pose_z_cm,
        ).to_pose(),
        "final_state": robot.state.to_pose(),
        "goal_reached": goal_reached,
        "stop_reason": stop_reason,
        "step_count": len(steps),
        "steps": steps,
    }


def create_world_to_canvas(points_xy: list[np.ndarray], width: int = 2000, height: int = 1800, margin: int = 160):
    world_xs = [point[0] for point in points_xy]
    world_ys = [point[1] for point in points_xy]
    min_world_x, max_world_x = min(world_xs), max(world_xs)
    min_world_y, max_world_y = min(world_ys), max(world_ys)
    span_world_x = max(max_world_x - min_world_x, 1.0)
    span_world_y = max(max_world_y - min_world_y, 1.0)
    scale = min((width - 2 * margin) / span_world_y, (height - 2 * margin) / span_world_x)

    def project(point_xy: np.ndarray) -> tuple[int, int]:
        canvas_x = int(round(width - margin - (point_xy[1] - min_world_y) * scale))
        canvas_y = int(round(height - margin - (point_xy[0] - min_world_x) * scale))
        return canvas_x, canvas_y

    return project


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
    left, right = sorted((top_left[0], bottom_right[0]))
    top, bottom = sorted((top_left[1], bottom_right[1]))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (left, top), (right, bottom), color, -1)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, canvas)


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


def draw_arrow(canvas: np.ndarray, point_xy: np.ndarray, theta_deg: float, color: tuple[int, int, int], project) -> None:
    start = project(point_xy)
    theta_rad = np.radians(theta_deg)
    end_world = point_xy + np.array([np.cos(theta_rad), np.sin(theta_rad)], dtype=np.float64) * 18.0
    end = project(end_world)
    cv2.arrowedLine(canvas, start, end, color, 3, cv2.LINE_AA, tipLength=0.22)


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


def draw_route_graph(canvas: np.ndarray, project) -> None:
    route_graph = build_core_route_graph()
    drawn_edges: set[tuple[int, int]] = set()
    for start_node_id, edges in route_graph["adjacency"].items():
        start_node = route_graph["nodes"][start_node_id]
        for edge in edges:
            end_node_id = int(edge["to"])
            edge_key = tuple(sorted((int(start_node_id), end_node_id)))
            if edge_key in drawn_edges:
                continue
            drawn_edges.add(edge_key)
            polyline = [
                np.array([start_node["x"], start_node["y"]], dtype=np.float64),
                *[
                    np.array([point["x"], point["y"]], dtype=np.float64)
                    for point in edge.get("via", [])
                ],
                np.array(
                    [
                        route_graph["nodes"][end_node_id]["x"],
                        route_graph["nodes"][end_node_id]["y"],
                    ],
                    dtype=np.float64,
                ),
            ]
            projected = [project(point_xy) for point_xy in polyline]
            for start_pt, end_pt in zip(projected[:-1], projected[1:]):
                cv2.line(canvas, start_pt, end_pt, (175, 185, 120), 3, cv2.LINE_AA)

    for node_id, node in route_graph["nodes"].items():
        point = project(np.array([node["x"], node["y"]], dtype=np.float64))
        cv2.circle(canvas, point, 7, (55, 95, 185), -1)
        cv2.circle(canvas, point, 11, (215, 225, 170), 2)
        cv2.putText(
            canvas,
            str(node_id),
            (point[0] + 10, point[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (45, 60, 120),
            2,
            cv2.LINE_AA,
        )


def render_trajectory(report: dict, output_path: Path) -> None:
    route_graph = build_core_route_graph()
    points = [
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([300.0, 300.0], dtype=np.float64),
        np.array([report["start_state"]["x"], report["start_state"]["y"]], dtype=np.float64),
        np.array([report["final_state"]["x"], report["final_state"]["y"]], dtype=np.float64),
    ]
    goal = report["goal"]["target"]
    points.append(np.array([goal["x"], goal["y"]], dtype=np.float64))
    for obstacle in load_obstacle_rects().values():
        points.append(np.array(obstacle["lower_right"], dtype=np.float64))
        points.append(np.array(obstacle["upper_left"], dtype=np.float64))
    for node in route_graph["nodes"].values():
        points.append(np.array([node["x"], node["y"]], dtype=np.float64))
    for edges in route_graph["adjacency"].values():
        for edge in edges:
            for waypoint in edge.get("via", []):
                points.append(np.array([waypoint["x"], waypoint["y"]], dtype=np.float64))
    for step in report["steps"]:
        state_before = step["true_state_before"]
        state_after = step["true_state_after"]
        points.append(np.array([state_before["x"], state_before["y"]], dtype=np.float64))
        points.append(np.array([state_after["x"], state_after["y"]], dtype=np.float64))
        for waypoint in step["navigation_result"].get("path_preview", []):
            points.append(np.array([waypoint["x"], waypoint["y"]], dtype=np.float64))

    canvas = np.full((1800, 2000, 3), 250, dtype=np.uint8)
    project = create_world_to_canvas(points, width=canvas.shape[1], height=canvas.shape[0])
    boundary_top_left = project(np.array([300.0, 300.0], dtype=np.float64))
    boundary_bottom_right = project(np.array([0.0, 0.0], dtype=np.float64))
    draw_dashed_rect(canvas, boundary_top_left, boundary_bottom_right, (110, 110, 110), thickness=3)

    for obstacle in load_obstacle_rects().values():
        fill_world_rect(canvas, obstacle["lower_right"], obstacle["upper_left"], project, color=(160, 190, 245), alpha=0.22)
        draw_world_rect(canvas, obstacle["lower_right"], obstacle["upper_left"], project, color=(70, 110, 220), thickness=2)

    draw_route_graph(canvas, project)
    draw_axes(canvas, project)

    path_points = []
    for step in report["steps"]:
        after = step["true_state_after"]
        point_xy = np.array([after["x"], after["y"]], dtype=np.float64)
        path_points.append(project(point_xy))
    if path_points:
        start_xy = np.array([report["start_state"]["x"], report["start_state"]["y"]], dtype=np.float64)
        start_pt = project(start_xy)
        cv2.circle(canvas, start_pt, 8, (80, 160, 240), -1)
        draw_arrow(canvas, start_xy, report["start_state"]["yaw_deg"], (80, 160, 240), project)
        for prev_pt, next_pt in zip([start_pt] + path_points[:-1], path_points):
            cv2.line(canvas, prev_pt, next_pt, (60, 200, 80), 3, cv2.LINE_AA)
        for step in report["steps"]:
            after = step["true_state_after"]
            point_xy = np.array([after["x"], after["y"]], dtype=np.float64)
            point = project(point_xy)
            command = step["navigation_result"]["next_action"]["command"]
            color = (0, 110, 255) if step["action_result"]["status"] != "done" else (60, 200, 80)
            cv2.circle(canvas, point, 6, color, -1)
            draw_arrow(canvas, point_xy, after["body_yaw_deg"], color, project)
            cv2.putText(canvas, f"{step['step_index']}:{command}", (point[0] + 8, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (35, 35, 35), 1, cv2.LINE_AA)

    goal_xy = np.array([goal["x"], goal["y"]], dtype=np.float64)
    goal_pt = project(goal_xy)
    cv2.circle(canvas, goal_pt, 10, (30, 30, 220), 2)
    cv2.putText(canvas, "goal", (goal_pt[0] + 12, goal_pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 220), 2, cv2.LINE_AA)
    cv2.line(canvas, (30, 34), (74, 34), (175, 185, 120), 3, cv2.LINE_AA)
    cv2.circle(canvas, (52, 34), 6, (55, 95, 185), -1)
    cv2.putText(canvas, "route graph", (84, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (45, 60, 120), 2, cv2.LINE_AA)

    summary = (
        f"steps={report['step_count']}  reached={report['goal_reached']}  "
        f"stop={report['stop_reason']}  final=({report['final_state']['x']:.1f},{report['final_state']['y']:.1f})"
    )
    cv2.putText(canvas, summary, (30, canvas.shape[0] - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.imwrite(str(output_path), canvas)


def save_report(report: dict, output_dir: Path) -> None:
    ensure_dir(output_dir)
    summary = {
        "robot_id": report["robot_id"],
        "goal": report["goal"],
        "motion": report["motion"],
        "seed": report["seed"],
        "start_state": report["start_state"],
        "final_state": report["final_state"],
        "goal_reached": report["goal_reached"],
        "stop_reason": report["stop_reason"],
        "step_count": report["step_count"],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "steps.json").write_text(json.dumps(report["steps"], ensure_ascii=False, indent=2), encoding="utf-8")
    render_trajectory(report, output_dir / "trajectory.jpg")


def main() -> int:
    args = parse_args()
    report = run_simulation(args)
    output_dir = Path(args.output_dir)
    save_report(report, output_dir)
    print(f"Simulation finished: goal_reached={report['goal_reached']} steps={report['step_count']} stop={report['stop_reason']}")
    print(f"Output dir: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
