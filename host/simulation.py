from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

from system_2.global_config import (
    SIMULATION_DEFAULTS,
    command_head_yaw_deg,
    command_lateral_distance_cm,
    command_linear_distance_cm,
    command_turn_delta_deg,
)
from system_2.host.environment import FieldEnvironment
from tag_odometry.tag_map import load_tag_pos


@dataclass(frozen=True)
class SimMotionConfig:
    forward_small_cm: float = command_linear_distance_cm("forward_small")
    forward_medium_cm: float = command_linear_distance_cm("forward_medium")
    forward_large_cm: float = command_linear_distance_cm("forward_large")
    forward_fast_cm: float = command_linear_distance_cm("forward_fast")
    backward_small_cm: float = abs(command_linear_distance_cm("backward_small"))
    backward_medium_cm: float = abs(command_linear_distance_cm("backward_medium"))
    side_step_cm: float = abs(command_lateral_distance_cm("side_left_small"))
    turn_small_deg: float = abs(command_turn_delta_deg("turn_left_small"))
    turn_medium_deg: float = abs(command_turn_delta_deg("turn_left_medium"))
    turn_large_deg: float = abs(command_turn_delta_deg("turn_left_large"))
    turn_very_large_deg: float = abs(command_turn_delta_deg("turn_left_very_large"))
    head_turn_deg: float = abs(command_head_yaw_deg("head_turn_left"))
    robot_radius_cm: float = SIMULATION_DEFAULTS["robot_radius_cm"]
    image_width: int = SIMULATION_DEFAULTS["image_width"]
    image_height: int = SIMULATION_DEFAULTS["image_height"]
    pose_z_cm: float = SIMULATION_DEFAULTS["pose_z_cm"]
    tag_max_distance_cm: float = SIMULATION_DEFAULTS["tag_max_distance_cm"]
    tag_fov_deg: float = SIMULATION_DEFAULTS["tag_fov_deg"]
    tag_preferred_distance_cm: float = SIMULATION_DEFAULTS["tag_preferred_distance_cm"]
    min_detection_quality: float = SIMULATION_DEFAULTS["min_detection_quality"]
    base_dropout_prob: float = SIMULATION_DEFAULTS["base_dropout_prob"]
    quality_dropout_scale: float = SIMULATION_DEFAULTS["quality_dropout_scale"]
    position_noise_std_cm: float = SIMULATION_DEFAULTS["position_noise_std_cm"]
    yaw_noise_std_deg: float = SIMULATION_DEFAULTS["yaw_noise_std_deg"]
    max_visible_tags: int = SIMULATION_DEFAULTS["max_visible_tags"]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SimRobotState:
    x: float
    y: float
    body_yaw_deg: float
    head_yaw_offset_deg: float = 0.0
    z: float = 0.0

    @property
    def camera_yaw_deg(self) -> float:
        return normalize_angle(self.body_yaw_deg + self.head_yaw_offset_deg)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_pose(self) -> dict:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "yaw_deg": float(self.body_yaw_deg),
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "frame": "world",
            "valid": True,
        }


@dataclass(frozen=True)
class SimActionResult:
    command_id: str
    command: str
    status: str
    error: str
    state_before: SimRobotState
    state_after: SimRobotState

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["state_before"] = asdict(self.state_before)
        payload["state_after"] = asdict(self.state_after)
        return payload


class SimulatedRobot:
    def __init__(
        self,
        environment: FieldEnvironment,
        initial_state: SimRobotState,
        motion: SimMotionConfig | None = None,
        seed: int | None = None,
    ):
        self.environment = environment
        self.state = initial_state
        self.motion = motion or SimMotionConfig()
        self.rng = random.Random(seed)
        self.tag_centers = self._load_tag_centers()

    def get_localization(self) -> dict:
        observations = self._simulate_tag_observations(self.state)
        if not observations:
            return self._invalid_localization("no_visible_tags")

        best_quality = observations[0]["quality"]
        if best_quality < self.motion.min_detection_quality:
            return self._invalid_localization("low_tag_quality")

        dropout_prob = self.motion.base_dropout_prob + self.motion.quality_dropout_scale * (1.0 - best_quality)
        if self.rng.random() < max(0.0, min(1.0, dropout_prob)):
            return self._invalid_localization("simulated_dropout")

        noisy_x = self._sample_noise(self.state.x, self.motion.position_noise_std_cm, best_quality)
        noisy_y = self._sample_noise(self.state.y, self.motion.position_noise_std_cm, best_quality)
        noisy_yaw = self._sample_noise(self.state.camera_yaw_deg, self.motion.yaw_noise_std_deg, best_quality)
        pose = {
            "x": float(noisy_x),
            "y": float(noisy_y),
            "z": float(self.state.z),
            "yaw_deg": float(normalize_angle(noisy_yaw)),
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "frame": "world",
            "valid": True,
        }
        tag_observations = [
            {
                "tag_id": int(item["tag_id"]),
                "center_x": float(item["center_x"]),
                "center_y": float(item["center_y"]),
                "min_x": float(item["min_x"]),
                "min_y": float(item["min_y"]),
                "max_x": float(item["max_x"]),
                "max_y": float(item["max_y"]),
                "decision_margin": float(item["quality"] * 100.0),
            }
            for item in observations
        ]
        return {
            "pose": dict(pose),
            "camera_pose": dict(pose),
            "tag_ids": [int(item["tag_id"]) for item in observations],
            "tag_observations": tag_observations,
            "tag_count": len(observations),
            "point_count": len(observations) * 4,
            "reprojection_error": float(max(0.05, (1.0 - best_quality) * 3.0)),
            "source": "simulation",
            "reason": "ok",
            "image_width": self.motion.image_width,
            "image_height": self.motion.image_height,
        }

    def apply_command(self, command: dict) -> SimActionResult:
        command_name = command["command"]
        state_before = self.state
        state_after = state_before
        status = "done"
        error = ""

        if command_name in {"noop", "stand"}:
            pass
        elif command_name == "forward_small":
            state_after, status, error = self._move_linear(state_before, self.motion.forward_small_cm)
        elif command_name == "forward_medium":
            state_after, status, error = self._move_linear(state_before, self.motion.forward_medium_cm)
        elif command_name == "forward_large":
            state_after, status, error = self._move_linear(state_before, self.motion.forward_large_cm)
        elif command_name == "forward_fast":
            state_after, status, error = self._move_linear(state_before, self.motion.forward_fast_cm)
        elif command_name == "backward_small":
            state_after, status, error = self._move_linear(state_before, -self.motion.backward_small_cm)
        elif command_name == "backward_medium":
            state_after, status, error = self._move_linear(state_before, -self.motion.backward_medium_cm)
        elif command_name == "side_left_small":
            state_after, status, error = self._move_lateral(state_before, self.motion.side_step_cm)
        elif command_name == "side_right_small":
            state_after, status, error = self._move_lateral(state_before, -self.motion.side_step_cm)
        elif command_name == "turn_left_small":
            state_after = self._turn_body(state_before, self.motion.turn_small_deg)
        elif command_name == "turn_right_small":
            state_after = self._turn_body(state_before, -self.motion.turn_small_deg)
        elif command_name == "turn_left_medium":
            state_after = self._turn_body(state_before, self.motion.turn_medium_deg)
        elif command_name == "turn_right_medium":
            state_after = self._turn_body(state_before, -self.motion.turn_medium_deg)
        elif command_name == "turn_left_large":
            state_after = self._turn_body(state_before, self.motion.turn_large_deg)
        elif command_name == "turn_right_large":
            state_after = self._turn_body(state_before, -self.motion.turn_large_deg)
        elif command_name == "turn_left_very_large":
            state_after = self._turn_body(state_before, self.motion.turn_very_large_deg)
        elif command_name == "turn_right_very_large":
            state_after = self._turn_body(state_before, -self.motion.turn_very_large_deg)
        elif command_name == "search_left":
            state_after = self._turn_body(state_before, self.motion.turn_large_deg)
        elif command_name == "search_right":
            state_after = self._turn_body(state_before, -self.motion.turn_large_deg)
        elif command_name == "head_turn_left":
            state_after = self._set_head_offset(state_before, self.motion.head_turn_deg)
        elif command_name == "head_turn_right":
            state_after = self._set_head_offset(state_before, -self.motion.head_turn_deg)
        elif command_name == "head_turn_front":
            state_after = self._set_head_offset(state_before, 0.0)
        else:
            status = "rejected"
            error = f"unsupported simulated command: {command_name}"

        if status == "done":
            self.state = state_after
        return SimActionResult(
            command_id=command["command_id"],
            command=command_name,
            status=status,
            error=error,
            state_before=state_before,
            state_after=self.state if status == "done" else state_before,
        )

    def _move_linear(self, state: SimRobotState, distance_cm: float) -> tuple[SimRobotState, str, str]:
        yaw_rad = math.radians(state.body_yaw_deg)
        new_x = state.x + distance_cm * math.cos(yaw_rad)
        new_y = state.y + distance_cm * math.sin(yaw_rad)
        if not self.environment.is_segment_collision_free(
            (state.x, state.y),
            (new_x, new_y),
            robot_radius=self.motion.robot_radius_cm,
        ):
            return state, "failed", "simulated_collision"
        return (
            SimRobotState(
                x=float(new_x),
                y=float(new_y),
                body_yaw_deg=float(state.body_yaw_deg),
                head_yaw_offset_deg=float(state.head_yaw_offset_deg),
                z=float(state.z),
            ),
            "done",
            "",
        )

    def _move_lateral(self, state: SimRobotState, distance_cm: float) -> tuple[SimRobotState, str, str]:
        yaw_rad = math.radians(state.body_yaw_deg + 90.0)
        new_x = state.x + distance_cm * math.cos(yaw_rad)
        new_y = state.y + distance_cm * math.sin(yaw_rad)
        if not self.environment.is_segment_collision_free(
            (state.x, state.y),
            (new_x, new_y),
            robot_radius=self.motion.robot_radius_cm,
        ):
            return state, "failed", "simulated_collision"
        return (
            SimRobotState(
                x=float(new_x),
                y=float(new_y),
                body_yaw_deg=float(state.body_yaw_deg),
                head_yaw_offset_deg=float(state.head_yaw_offset_deg),
                z=float(state.z),
            ),
            "done",
            "",
        )

    @staticmethod
    def _turn_body(state: SimRobotState, delta_yaw_deg: float) -> SimRobotState:
        return SimRobotState(
            x=float(state.x),
            y=float(state.y),
            body_yaw_deg=float(normalize_angle(state.body_yaw_deg + delta_yaw_deg)),
            head_yaw_offset_deg=float(state.head_yaw_offset_deg),
            z=float(state.z),
        )

    @staticmethod
    def _set_head_offset(state: SimRobotState, head_offset_deg: float) -> SimRobotState:
        return SimRobotState(
            x=float(state.x),
            y=float(state.y),
            body_yaw_deg=float(state.body_yaw_deg),
            head_yaw_offset_deg=float(head_offset_deg),
            z=float(state.z),
        )

    def _simulate_tag_observations(self, state: SimRobotState) -> list[dict]:
        visible = []
        half_fov = self.motion.tag_fov_deg / 2.0
        for tag_id, center_xy in self.tag_centers.items():
            dx = center_xy[0] - state.x
            dy = center_xy[1] - state.y
            distance = math.hypot(dx, dy)
            if distance < 1e-6 or distance > self.motion.tag_max_distance_cm:
                continue
            bearing_deg = math.degrees(math.atan2(dy, dx))
            relative_deg = normalize_angle(bearing_deg - state.camera_yaw_deg)
            if abs(relative_deg) > half_fov:
                continue

            distance_quality = 1.0
            if distance > self.motion.tag_preferred_distance_cm:
                distance_quality = max(
                    0.0,
                    1.0 - (distance - self.motion.tag_preferred_distance_cm) / max(
                        1.0,
                        self.motion.tag_max_distance_cm - self.motion.tag_preferred_distance_cm,
                    ),
                )
            angle_quality = max(0.0, 1.0 - abs(relative_deg) / max(1.0, half_fov))
            quality = distance_quality * angle_quality
            if quality <= 0.0:
                continue

            center_x = self.motion.image_width * (0.5 + 0.46 * (relative_deg / max(1.0, half_fov)))
            center_y = self.motion.image_height * 0.52
            box_size = max(12.0, 1400.0 / max(distance, 20.0))
            visible.append(
                {
                    "tag_id": int(tag_id),
                    "distance": float(distance),
                    "relative_deg": float(relative_deg),
                    "quality": float(quality),
                    "center_x": float(center_x),
                    "center_y": float(center_y),
                    "min_x": float(center_x - box_size / 2.0),
                    "min_y": float(center_y - box_size / 2.0),
                    "max_x": float(center_x + box_size / 2.0),
                    "max_y": float(center_y + box_size / 2.0),
                }
            )

        visible.sort(key=lambda item: (-item["quality"], item["distance"]))
        return visible[: self.motion.max_visible_tags]

    def _invalid_localization(self, reason: str) -> dict:
        invalid_pose = {
            "x": 0.0,
            "y": 0.0,
            "z": float(self.state.z),
            "yaw_deg": 0.0,
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "frame": "world",
            "valid": False,
        }
        return {
            "pose": dict(invalid_pose),
            "camera_pose": dict(invalid_pose),
            "tag_ids": [],
            "tag_observations": [],
            "tag_count": 0,
            "point_count": 0,
            "reprojection_error": -1.0,
            "source": "simulation",
            "reason": reason,
            "image_width": self.motion.image_width,
            "image_height": self.motion.image_height,
        }

    def _sample_noise(self, mean: float, base_std: float, quality: float) -> float:
        scaled_std = base_std * (1.0 + 1.5 * (1.0 - quality))
        return self.rng.gauss(mean, scaled_std)

    @staticmethod
    def _load_tag_centers() -> dict[int, tuple[float, float]]:
        tag_centers = {}
        for tag_id, corners in load_tag_pos().items():
            center_xy = corners[:, :2].mean(axis=0)
            tag_centers[int(tag_id)] = (float(center_xy[0]), float(center_xy[1]))
        return tag_centers


def normalize_angle(angle: float) -> float:
    while angle > 180.0:
        angle -= 360.0
    while angle < -180.0:
        angle += 360.0
    return angle
