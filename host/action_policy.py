import math


class ActionPolicy:
    def __init__(
        self,
        arrival_threshold: float = 8.0,
        turn_enter_threshold: float = 35.0,
        turn_exit_threshold: float = 12.0,
        drive_heading_tolerance: float = 25.0,
        final_heading_threshold: float = 20.0,
        heading_zero_xy_tolerance: float = 5.0,
        final_heading_distance: float = 18.0,
        enable_fast_forward: bool = False,
    ):
        self.arrival_threshold = arrival_threshold
        self.turn_enter_threshold = turn_enter_threshold
        self.turn_exit_threshold = turn_exit_threshold
        self.drive_heading_tolerance = drive_heading_tolerance
        self.final_heading_threshold = final_heading_threshold
        self.heading_zero_xy_tolerance = heading_zero_xy_tolerance
        self.final_heading_distance = final_heading_distance
        self.enable_fast_forward = enable_fast_forward
        self._command_seq = 0
        self.field_min = 0.0
        self.field_max = 300.0
        self.inward_margin = 40.0
        self.final_approach_direct_distance = 20.0
        self.final_approach_sticky_distance = 12.0
        self.final_yaw_align_distance = 4.0
        self.final_approach_drive_distance_limit = 30.0
        self.entry_drive_heading_tolerance = 15.0
        self.entry_path_deviation_tolerance = 10.0
        self.reentry_drive_heading_tolerance = 20.0
        self.reentry_path_deviation_tolerance = 15.0
        self.edge_commit_drive_heading_tolerance = 25.0
        self.edge_commit_path_deviation_tolerance = 15.0

    def decide(
        self,
        localization: dict,
        goal: dict | None,
        path_preview: list[dict],
        planner_failed: bool = False,
        action_failed: bool = False,
        target_heading_deg: float | None = None,
        target_source_override: str | None = None,
        target_point: dict | None = None,
        execution_mode: str = "ENTRY_APPROACH",
        control_mode: str = "TURN",
        forward_commit_remaining: int = 0,
        distance_to_edge_end_cm: float | None = None,
        turn_prepare_active: bool = False,
        goal_heading_active: bool = True,
        path_deviation_cm: float | None = None,
        turn_enter_threshold: float | None = None,
        turn_exit_threshold: float | None = None,
        drive_heading_tolerance: float | None = None,
        entry_drive_heading_tolerance: float | None = None,
        entry_path_deviation_tolerance: float | None = None,
    ) -> tuple[dict, dict]:
        pose = localization["pose"]
        if not pose["valid"]:
            debug = {
                "planner_status": "skip_due_to_invalid_localization",
                "localization_confidence": localization.get("confidence", "invalid"),
                "observation_valid": localization.get("observation_valid", False),
            }
            return self._command("stand"), debug
        if goal is None:
            return self._command("noop", blocking=False, timeout_ms=0), {
                "planner_status": "no_goal",
            }

        enter_threshold = self.turn_enter_threshold if turn_enter_threshold is None else turn_enter_threshold
        exit_threshold = self.turn_exit_threshold if turn_exit_threshold is None else turn_exit_threshold
        drive_tolerance = (
            self.drive_heading_tolerance if drive_heading_tolerance is None else drive_heading_tolerance
        )

        goal_dx = goal["x"] - pose["x"]
        goal_dy = goal["y"] - pose["y"]
        distance_to_goal = math.hypot(goal_dx, goal_dy)

        target = target_point
        if target is None:
            if path_preview:
                target = path_preview[0]
            else:
                target = goal
        dx = target["x"] - pose["x"]
        dy = target["y"] - pose["y"]
        target_distance = math.hypot(dx, dy)

        goal_has_desired_yaw = goal.get("desired_yaw_deg") is not None
        desired_yaw_deg = goal.get("desired_yaw_deg") if goal_heading_active else None
        inward_heading = None if execution_mode == "FINAL_APPROACH" else self._inward_heading(pose)
        if inward_heading is not None:
            resolved_target_heading = inward_heading
            target_source = "inward_constraint"
        elif desired_yaw_deg is not None and distance_to_goal <= self.final_heading_distance:
            resolved_target_heading = desired_yaw_deg
            target_source = "desired_yaw"
        elif target_heading_deg is not None:
            resolved_target_heading = target_heading_deg
            target_source = target_source_override or "path_segment"
        else:
            resolved_target_heading = math.degrees(math.atan2(dy, dx))
            target_source = target_source_override or ("goal" if target is goal else "path_preview")

        heading_error = self._normalize_angle(resolved_target_heading - pose["yaw_deg"])
        if (
            desired_yaw_deg is None
            and abs(dx) < self.heading_zero_xy_tolerance
            and abs(dy) < self.heading_zero_xy_tolerance
        ):
            heading_error = 0.0

        debug = {
            "distance_to_goal": round(distance_to_goal, 3),
            "target_distance": round(target_distance, 3),
            "heading_error_deg": round(heading_error, 3),
            "planner_status": "planner_failed" if planner_failed else "ok",
            "action_failed": action_failed,
            "target_source": target_source,
            "target_heading_deg": round(resolved_target_heading, 3),
            "target_point": {
                "x": round(target["x"], 3),
                "y": round(target["y"], 3),
            } if target is not None else None,
            "desired_yaw_deg": round(desired_yaw_deg, 3) if desired_yaw_deg is not None else None,
            "inward_heading_deg": round(inward_heading, 3) if inward_heading is not None else None,
            "execution_mode": execution_mode,
            "control_mode": control_mode,
            "forward_commit_remaining": forward_commit_remaining,
            "distance_to_edge_end_cm": round(distance_to_edge_end_cm, 3)
            if distance_to_edge_end_cm is not None else None,
            "turn_prepare_active": turn_prepare_active,
            "goal_heading_active": goal_heading_active,
            "path_deviation_cm": round(path_deviation_cm, 3) if path_deviation_cm is not None else None,
            "turn_enter_threshold": round(enter_threshold, 3),
            "turn_exit_threshold": round(exit_threshold, 3),
            "drive_heading_tolerance": round(drive_tolerance, 3),
            "entry_drive_heading_tolerance": round(
                self.entry_drive_heading_tolerance
                if entry_drive_heading_tolerance is None else entry_drive_heading_tolerance,
                3,
            ),
            "entry_path_deviation_tolerance": round(
                self.entry_path_deviation_tolerance
                if entry_path_deviation_tolerance is None else entry_path_deviation_tolerance,
                3,
            ),
        }

        skip_early_arrival_stop = (
            execution_mode == "FINAL_APPROACH"
            and goal_has_desired_yaw
            and desired_yaw_deg is None
        )

        if distance_to_goal <= self.arrival_threshold:
            if desired_yaw_deg is not None:
                if abs(heading_error) <= self.final_heading_threshold:
                    return self._command("stand"), debug
            elif not skip_early_arrival_stop:
                return self._command("stand"), debug
        if action_failed and abs(heading_error) <= exit_threshold:
            return self._command("stand"), debug

        if execution_mode == "FINAL_APPROACH":
            if abs(heading_error) > enter_threshold:
                turn_command = self._turn_command(heading_error)
                if turn_command is not None:
                    debug["next_control_mode"] = "TURN"
                    return self._command(turn_command), debug
            debug["next_control_mode"] = "DRIVE"
            debug["final_approach_drive_distance_limit"] = round(
                self.final_approach_drive_distance_limit,
                3,
            )
            if target_distance > self.final_approach_drive_distance_limit:
                return self._command("stand"), debug
            return self._command("forward_medium"), debug

        if execution_mode == "NODE_SCAN":
            debug["next_control_mode"] = "TURN"
            return self._command("stand"), debug

        if execution_mode == "NODE_TURN":
            if abs(heading_error) > exit_threshold:
                turn_command = self._turn_command(heading_error)
                if turn_command is not None:
                    debug["next_control_mode"] = "TURN"
                    return self._command(turn_command), debug
            debug["next_control_mode"] = "TURN"
            return self._command("stand"), debug

        if execution_mode == "EDGE_COMMIT":
            edge_commit_heading_tolerance = (
                exit_threshold
                if path_deviation_cm is not None
                and path_deviation_cm > self.edge_commit_path_deviation_tolerance
                else self.edge_commit_drive_heading_tolerance
            )
            debug["edge_commit_heading_tolerance"] = round(edge_commit_heading_tolerance, 3)
            debug["edge_commit_path_deviation_tolerance"] = round(
                self.edge_commit_path_deviation_tolerance,
                3,
            )
            if abs(heading_error) > edge_commit_heading_tolerance:
                turn_command = self._turn_command(heading_error)
                if turn_command is not None:
                    debug["next_control_mode"] = "TURN"
                    return self._command(turn_command), debug
            debug["next_control_mode"] = "DRIVE"
            return self._command("forward_medium"), debug

        if execution_mode == "ENTRY_APPROACH":
            entry_heading_tolerance = (
                self.entry_drive_heading_tolerance
                if entry_drive_heading_tolerance is None else entry_drive_heading_tolerance
            )
            entry_path_tolerance = (
                self.entry_path_deviation_tolerance
                if entry_path_deviation_tolerance is None else entry_path_deviation_tolerance
            )
            if abs(heading_error) > entry_heading_tolerance:
                turn_command = self._turn_command(heading_error)
                if turn_command is not None:
                    debug["next_control_mode"] = "TURN"
                    return self._command(turn_command), debug
            if path_deviation_cm is not None and path_deviation_cm > entry_path_tolerance:
                debug["next_control_mode"] = "TURN"
                return self._command("stand"), debug
            debug["next_control_mode"] = "DRIVE"
            return self._command("forward_medium"), debug

        next_mode = "TURN" if control_mode == "TURN" else "DRIVE"
        if next_mode == "TURN":
            if abs(heading_error) > exit_threshold:
                turn_command = self._turn_command(heading_error)
                if turn_command is not None:
                    debug["next_control_mode"] = "TURN"
                    return self._command(turn_command), debug
            next_mode = "DRIVE"

        hard_turn_threshold = max(enter_threshold, drive_tolerance)
        if abs(heading_error) > hard_turn_threshold:
            turn_command = self._turn_command(heading_error)
            if turn_command is not None:
                debug["next_control_mode"] = "TURN"
                return self._command(turn_command), debug

        if abs(heading_error) > drive_tolerance and forward_commit_remaining <= 0:
            turn_command = self._turn_command(heading_error)
            if turn_command is not None:
                debug["next_control_mode"] = "TURN"
                return self._command(turn_command), debug

        debug["next_control_mode"] = "DRIVE"
        if turn_prepare_active:
            return self._command("forward_medium"), debug
        if self.enable_fast_forward and target_distance > 80.0:
            return self._command("forward_fast"), debug
        if target_distance > 45.0 and abs(heading_error) <= min(drive_tolerance, 10.0):
            return self._command("forward_large"), debug
        return self._command("forward_medium"), debug

    def _turn_command(self, heading_error: float) -> str | None:
        abs_error = abs(heading_error)
        if abs_error < 1e-6:
            return None
        if abs_error >= 30.0:
            magnitude = "large"
        elif abs_error >= 15.0:
            magnitude = "medium"
        else:
            magnitude = "small"
        direction = "left" if heading_error > 0 else "right"
        return f"turn_{direction}_{magnitude}"

    def _command(self, name: str, blocking: bool = True, timeout_ms: int = 3000) -> dict:
        self._command_seq += 1
        return {
            "command_id": f"cmd-{self._command_seq:06d}",
            "command": name,
            "params": {"repeat": 1},
            "blocking": blocking,
            "timeout_ms": timeout_ms,
        }

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        while angle > 180.0:
            angle -= 360.0
        while angle < -180.0:
            angle += 360.0
        return angle

    def _inward_heading(self, pose: dict) -> float | None:
        inward_x = 0.0
        inward_y = 0.0
        if pose["x"] <= self.field_min + self.inward_margin:
            inward_x += 1.0
        elif pose["x"] >= self.field_max - self.inward_margin:
            inward_x -= 1.0

        if pose["y"] <= self.field_min + self.inward_margin:
            inward_y += 1.0
        elif pose["y"] >= self.field_max - self.inward_margin:
            inward_y -= 1.0

        if abs(inward_x) < 1e-6 and abs(inward_y) < 1e-6:
            return None
        return math.degrees(math.atan2(inward_y, inward_x))
