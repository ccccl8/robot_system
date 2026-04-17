"""Global knobs for system_2 command behavior.

Edit this file to align host-side motion prediction, simulation defaults,
and robot-side action timing with the real robot.
"""

from __future__ import annotations


SYSTEM_CONFIG = {
    "aggressive_open_loop_enabled": True,
    "aggressive_batch_size": 10,
    "boundary_scan_sequence": [
        "head_turn_left",
        "head_turn_right",
        "head_turn_front",
    ],
}


COMMAND_SPECS: dict[str, dict] = {
    "noop": {
        "linear_cm": 0.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 0.0,
        "robot_command": None,
    },
    "stand": {
        "linear_cm": 0.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 1.5,
        "robot_command": "Stand",
    },
    "forward_small": {
        "linear_cm": 5.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 2.2,
        "robot_command": "Forwalk01",
    },
    "forward_medium": {
        "linear_cm": 10.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 7.0,
        "robot_command": "Forwalk02",
    },
    "forward_large": {
        "linear_cm": 25.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 15.0,
        "robot_command": "Forwalk05",
    },
    "forward_fast": {
        "linear_cm": 30.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 2.4,
        "robot_command": "fastForward03",
    },
    "backward_small": {
        "linear_cm": -3.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 2.0,
        "robot_command": "Back1Run",
    },
    "backward_medium": {
        "linear_cm": -6.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 5,
        "robot_command": "Back2Run",
    },
    "turn_left_small": {
        "linear_cm": 0.0,
        "yaw_deg": 25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005L",
    },
    "turn_right_small": {
        "linear_cm": 0.0,
        "yaw_deg": -25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005R",
    },
    "turn_left_medium": {
        "linear_cm": 0.0,
        "yaw_deg": 25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005L",
    },
    "turn_right_medium": {
        "linear_cm": 0.0,
        "yaw_deg": -25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005R",
    },
    "turn_left_large": {
        "linear_cm": 0.0,
        "yaw_deg": 25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005L",
    },
    "turn_right_large": {
        "linear_cm": 0.0,
        "yaw_deg": -25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005R",
    },
    "turn_left_very_large": {
        "linear_cm": 0.0,
        "yaw_deg": 40.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 6.0,
        "robot_command": "turn010L",
    },
    "turn_right_very_large": {
        "linear_cm": 0.0,
        "yaw_deg": -40.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 6.0,
        "robot_command": "turn010R",
    },
    "side_left_small": {
        "linear_cm": 0.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "lateral_cm": 6.0,
        "wait_time_sec": 1.8,
        "robot_command": "Left02move",
    },
    "side_right_small": {
        "linear_cm": 0.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "lateral_cm": -6.0,
        "wait_time_sec": 1.8,
        "robot_command": "Right02move",
    },
    "search_left": {
        "linear_cm": 0.0,
        "yaw_deg": 25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005L",
    },
    "search_right": {
        "linear_cm": 0.0,
        "yaw_deg": -25.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 3.0,
        "robot_command": "turn005R",
    },
    "head_turn_left": {
        "linear_cm": 0.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 70.0,
        "wait_time_sec": 1.6,
        "robot_command": "HeadTurn190",
    },
    "head_turn_front": {
        "linear_cm": 0.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": 0.0,
        "wait_time_sec": 1.6,
        "robot_command": "HeadTurnMM",
    },
    "head_turn_right": {
        "linear_cm": 0.0,
        "yaw_deg": 0.0,
        "head_yaw_deg": -70.0,
        "wait_time_sec": 1.6,
        "robot_command": "HeadTurn010",
    },
}


SIMULATION_DEFAULTS = {
    "robot_radius_cm": 16.0,
    "image_width": 640,
    "image_height": 480,
    "pose_z_cm": 0.0,
    "tag_max_distance_cm": 140.0,
    "tag_fov_deg": 120.0,
    "tag_preferred_distance_cm": 90.0,
    "min_detection_quality": 0.12,
    "base_dropout_prob": 0.0,
    "quality_dropout_scale": 0.35,
    "position_noise_std_cm": 1.2,
    "yaw_noise_std_deg": 4.0,
    "max_visible_tags": 6,
}


def _command_value(command_name: str, key: str, default: float = 0.0) -> float:
    spec = COMMAND_SPECS.get(command_name, {})
    return float(spec.get(key, default))


def command_linear_distance_cm(command_name: str) -> float:
    return _command_value(command_name, "linear_cm")


def command_turn_delta_deg(command_name: str) -> float:
    return _command_value(command_name, "yaw_deg")


def command_head_yaw_deg(command_name: str) -> float:
    return _command_value(command_name, "head_yaw_deg")


def command_lateral_distance_cm(command_name: str) -> float:
    return _command_value(command_name, "lateral_cm")


def command_wait_time_sec(command_name: str, default: float = 2.0) -> float:
    spec = COMMAND_SPECS.get(command_name)
    if spec is None:
        return float(default)
    return float(spec.get("wait_time_sec", default))


def command_robot_name(command_name: str) -> str | None:
    spec = COMMAND_SPECS.get(command_name, {})
    value = spec.get("robot_command")
    return None if value is None else str(value)
