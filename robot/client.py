import argparse
import time
from typing import Optional

from system_2.global_config import SYSTEM_CONFIG
from system_2.robot.action_executor import ActionExecutor
from system_2.robot.capture import capture_image_array, capture_image_with_path
from system_2.robot.host_interface import HostInterface


def run_once(host_ip=None, host_port=None):
    host = HostInterface(host_ip=host_ip, host_port=host_port)
    if not host.check_connection():
        print("Host connection failed")
        return 1

    image, image_path = capture_image_with_path("stage2_once.jpg")
    if image is None:
        print("Capture failed")
        return 2

    localization = host.localize_image(image)
    if localization is None:
        print("Upload or localization failed")
        return 3

    pose = localization["pose"]
    print("Localization result:")
    print(
        f"x={pose['x']:.2f}, y={pose['y']:.2f}, z={pose['z']:.2f}, "
        f"yaw={pose['yaw_deg']:.2f}, valid={pose['valid']}"
    )
    print(
        f"tags={localization['tag_ids']}, "
        f"reprojection_error={localization['reprojection_error']:.3f}, "
        f"reason={localization['reason']}"
    )
    print(f"image_path={image_path}")
    return 0


def _build_goal_payload(goal_x: Optional[float], goal_y: Optional[float], goal_tag: Optional[int]) -> dict:
    goal_payload = {"goal_id": "goal-0001"}
    if goal_tag is not None:
        goal_payload.update(
            {
                "tag_id": int(goal_tag),
                "mode": "tag_goal",
            }
        )
    else:
        goal_payload.update(
            {
                "target": {"x": goal_x, "y": goal_y},
                "mode": "single_goal",
            }
        )
    return goal_payload


def _print_goal_result(goal_x: Optional[float], goal_y: Optional[float], goal_tag: Optional[int], goal_result: dict) -> None:
    resolved_goal = goal_result.get("resolved_goal", {}) if isinstance(goal_result, dict) else {}
    if goal_tag is not None:
        target = resolved_goal.get("target", {})
        print(
            f"Goal set from tag: {goal_tag}, "
            f"resolved=({target.get('x')}, {target.get('y')}), "
            f"yaw={target.get('desired_yaw_deg')}"
        )
        return
    print(f"Goal set: ({goal_x:.1f}, {goal_y:.1f})")


def _capture_boundary_scan(executor: ActionExecutor, batch_index: int):
    scan_images = {}
    scan_paths = {}
    for scan_step, command_name in enumerate(SYSTEM_CONFIG["boundary_scan_sequence"]):
        scan_label = command_name.removeprefix("head_turn_")
        scan_command = {
            "command_id": f"scan-{batch_index:03d}-{scan_step:02d}",
            "command": command_name,
        }
        executor.execute(scan_command)
        image_label = f"batch_{batch_index:03d}_{scan_label}.jpg"
        image, image_path = capture_image_with_path(image_label)
        if image is None:
            return None, None
        scan_images[scan_label] = image
        scan_paths[scan_label] = image_path
    return scan_images, scan_paths


def run_tick_loop(
    robot_id: str,
    goal_x: Optional[float],
    goal_y: Optional[float],
    goal_tag: Optional[int] = None,
    host_ip=None,
    host_port=None,
    max_steps=20,
    dry_run=True,
):
    host = HostInterface(host_ip=host_ip, host_port=host_port)
    executor = ActionExecutor(dry_run=dry_run)
    post_action_settle_time = 0.0 if dry_run else 1.0
    if not host.check_connection():
        print("Host connection failed")
        return 1

    goal_payload = _build_goal_payload(goal_x, goal_y, goal_tag)
    goal_result = host.set_goal(robot_id, goal_payload)
    if goal_result is None:
        print("Set goal failed")
        return 2

    _print_goal_result(goal_x, goal_y, goal_tag, goal_result)
    last_action = None
    for step in range(max_steps):
        image_label = f"tick_{step:03d}.jpg"
        image, image_path = capture_image_with_path(image_label)
        if image is None:
            print("Capture failed")
            return 3

        tick_data = host.tick(
            robot_id,
            image,
            last_action=last_action,
            image_label=image_label,
            image_path=image_path,
        )
        if tick_data is None:
            print("Tick request failed")
            return 4

        localization = tick_data["localization"]
        pose = localization["pose"]
        action = tick_data["next_action"]
        print(
            f"[step {step + 1}] tick={tick_data.get('tick_index')} state={tick_data['state']} "
            f"x={pose['x']:.2f}, y={pose['y']:.2f}, yaw={pose['yaw_deg']:.2f}, "
            f"valid={pose['valid']}, action={action['command']}, image={image_path}"
        )
        debug = tick_data.get("debug", {})
        if debug:
            print(
                "  "
                f"dist={debug.get('distance_to_goal')} "
                f"heading={debug.get('heading_error_deg')} "
                f"planner_fail={debug.get('planner_fail_count')} "
                f"action_fail={debug.get('action_fail_count')} "
                f"recovery={debug.get('recovery')}"
            )

        last_action = executor.execute(action)
        if post_action_settle_time > 0:
            time.sleep(post_action_settle_time)
        if tick_data["goal_reached"]:
            print("Goal reached")
            return 0

    print("Max steps exceeded, task not finished")
    return 5


def run_batch_loop(
    robot_id: str,
    goal_x: Optional[float],
    goal_y: Optional[float],
    goal_tag: Optional[int] = None,
    host_ip=None,
    host_port=None,
    max_steps=20,
    dry_run=True,
):
    host = HostInterface(host_ip=host_ip, host_port=host_port)
    executor = ActionExecutor(dry_run=dry_run)
    if not host.check_connection():
        print("Host connection failed")
        return 1

    goal_payload = _build_goal_payload(goal_x, goal_y, goal_tag)
    goal_result = host.set_goal(robot_id, goal_payload)
    if goal_result is None:
        print("Set goal failed")
        return 2
    _print_goal_result(goal_x, goal_y, goal_tag, goal_result)

    planned_batch_size = int(SYSTEM_CONFIG["aggressive_batch_size"])
    batch_index = 0
    executed_step_count = 0
    last_actions = []

    while executed_step_count < max_steps:
        scan_images, scan_paths = _capture_boundary_scan(executor, batch_index)
        if scan_images is None:
            print("Boundary scan capture failed")
            return 3

        remaining_steps = max_steps - executed_step_count
        batch_label = f"batch_{batch_index:03d}"
        tick_data = host.batch_tick(
            robot_id,
            scan_images=scan_images,
            last_actions=last_actions,
            image_label=batch_label,
            image_paths=scan_paths,
            max_batch_size=min(planned_batch_size, remaining_steps),
        )
        if tick_data is None:
            print("Batch tick request failed")
            return 4

        localization = tick_data["localization"]
        pose = localization["pose"]
        action_batch = tick_data.get("action_batch", [])
        debug = tick_data.get("debug", {})
        print(
            f"[batch {batch_index + 1}] tick={tick_data.get('tick_index')} state={tick_data['state']} "
            f"x={pose['x']:.2f}, y={pose['y']:.2f}, yaw={pose['yaw_deg']:.2f}, "
            f"valid={pose['valid']}, batch_size={len(action_batch)}, "
            f"stop={debug.get('batch_stop_reason')}"
        )
        if debug:
            print(
                "  "
                f"dist={debug.get('distance_to_goal')} "
                f"obs_valid={debug.get('observation_valid')} "
                f"loc_reason={debug.get('boundary_localization_reason')} "
                f"replan={debug.get('tracking_replan_reason')}"
            )

        if tick_data["goal_reached"]:
            print("Goal reached")
            return 0
        if not action_batch:
            print("No action batch returned, stop")
            return 5

        executed_batch_actions = []
        for batch_step, action in enumerate(action_batch, start=1):
            result = executor.execute(action)
            executed_batch_actions.append(result)
            executed_step_count += 1
            print(
                f"  [exec {executed_step_count:03d}] "
                f"batch_step={batch_step} action={action['command']} status={result['status']}"
            )
            if executed_step_count >= max_steps:
                break

        last_actions = executed_batch_actions
        batch_index += 1

    print("Max steps exceeded, task not finished")
    return 6


def main():
    parser = argparse.ArgumentParser(description="system robot client")
    parser.add_argument("--host-ip", default=None)
    parser.add_argument("--host-port", type=int, default=None)
    parser.add_argument("--robot-id", default="robot_1")
    goal_group = parser.add_mutually_exclusive_group()
    goal_group.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))
    goal_group.add_argument("--goal-tag", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--real-run", action="store_true")
    parser.add_argument("--single-step", action="store_true", help="use legacy one-action-per-tick loop")
    args = parser.parse_args()
    if args.goal or args.goal_tag is not None:
        runner = run_tick_loop
        if SYSTEM_CONFIG.get("aggressive_open_loop_enabled", False) and not args.single_step:
            runner = run_batch_loop
        raise SystemExit(
            runner(
                robot_id=args.robot_id,
                goal_x=args.goal[0] if args.goal else None,
                goal_y=args.goal[1] if args.goal else None,
                goal_tag=args.goal_tag,
                host_ip=args.host_ip,
                host_port=args.host_port,
                max_steps=args.max_steps,
                dry_run=not args.real_run,
            )
        )
    raise SystemExit(run_once(args.host_ip, args.host_port))


if __name__ == "__main__":
    main()
