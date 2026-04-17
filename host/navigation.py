import copy
import math

from system_2.global_config import (
    SYSTEM_CONFIG,
    command_lateral_distance_cm,
    command_linear_distance_cm,
    command_turn_delta_deg,
)
from system_2.host.action_policy import ActionPolicy
from system_2.host.environment import FieldEnvironment
from system_2.host.event_logger import EventLogger
from system_2.host.planner import RRTStarPlanner
from system_2.host.state_machine import HostState, SessionStore


class NavigationService:
    _COMMAND_LINEAR_DISTANCE_CM = {
        name: command_linear_distance_cm(name)
        for name in (
            "forward_small",
            "forward_medium",
            "forward_large",
            "forward_fast",
            "backward_small",
            "backward_medium",
        )
    }
    _COMMAND_TURN_DELTA_DEG = {
        name: command_turn_delta_deg(name)
        for name in (
            "turn_left_small",
            "turn_right_small",
            "turn_left_medium",
            "turn_right_medium",
            "turn_left_large",
            "turn_right_large",
            "turn_left_very_large",
            "turn_right_very_large",
            "search_left",
            "search_right",
        )
    }

    def __init__(
        self,
        logger: EventLogger | None = None,
        enable_fast_forward: bool = False,
        enable_recovery_delay: bool = True,
    ):
        self.sessions = SessionStore()
        self.environment = FieldEnvironment()
        self.planner = RRTStarPlanner(self.environment)
        self.action_policy = ActionPolicy(enable_fast_forward=enable_fast_forward)
        self.logger = logger or EventLogger()
        self.enable_recovery_delay = enable_recovery_delay
        self.max_pose_jump = 80.0
        self.max_prediction_position_error = 35.0
        self.max_prediction_yaw_error = 50.0
        self.arrival_confirm_frames = 2
        self.goal_reach_tolerance_cm = 10.0
        self.max_invalid_localization_count = 8
        self.max_predicted_navigation_count = 4
        self.max_action_fail_count = 3
        self.max_planner_fail_count = 3
        self.warmup_action_count = 6
        self.min_anchor_count = 3
        self.turn_enter_threshold = 35.0
        self.turn_exit_threshold = 12.0
        self.drive_heading_tolerance = 25.0
        self.lookahead_distance_cm = 20.0
        self.open_loop_forward_step_cm = 5.0
        self.forward_commit_steps = 2
        self.replan_interval_ticks = 3
        self.path_deviation_replan_cm = 15.0
        self.waypoint_reach_cm = 12.0
        self._core_route_points = self._build_core_route_points()

    def set_goal(self, robot_id: str, goal: dict) -> dict:
        session = self.sessions.get(robot_id)
        session.goal_id = goal["goal_id"]
        session.goal = goal["target"]
        session.goal_reached = False
        session.error = None
        session.path_preview = []
        session.last_command = None
        session.state = HostState.WAIT_FRAME
        session.valid_localization_count = 0
        session.invalid_localization_count = 0
        session.predicted_navigation_count = 0
        session.arrival_confirm_count = 0
        session.last_distance_to_goal = None
        session.last_valid_pose = None
        session.planner_fail_count = 0
        session.action_fail_count = 0
        session.recovery_count = 0
        session.pose_at_last_command = None
        session.last_verification = None
        session.trusted_pose = None
        session.predicted_pose = None
        session.completed_action_count = 0
        session.consistency_anchor_count = 0
        session.trajectory_consistency_enabled = False
        session.pending_decision_command = None
        session.pending_decision_count = 0
        session.head_scan_stage = None
        session.head_scan_reference_pose = None
        session.head_scan_left_pose = None
        session.head_scan_right_pose = None
        session.head_scan_fused_pose = None
        session.planned_path = []
        session.path_segment_index = 0
        session.route_edge_index = 0
        session.execution_mode = "ENTRY_APPROACH"
        session.edge_progress_state = None
        session.edge_heading_deg = None
        session.next_edge_heading_deg = None
        session.node_turn_target_heading_deg = None
        session.distance_to_edge_end_cm = None
        session.turn_prepare_active = False
        session.turn_prepare_distance_cm = 15.0
        session.edge_commit_edge_index = -1
        session.edge_commit_steps_remaining = 0
        session.edge_commit_total_steps = 0
        session.edge_commit_target_point = None
        session.node_scan_edge_index = -1
        session.node_scan_completed_edge_index = -1
        session.control_mode = "TURN"
        session.alignment_target_yaw_deg = None
        session.forward_commit_remaining = 0
        session.last_replan_tick = -999999
        session.route_graph_locked_node_ids = []
        self.logger.log(
            "goal_set",
            {
                "robot_id": robot_id,
                "goal_id": session.goal_id,
                "goal": session.goal,
            },
        )
        return {
            "goal_id": session.goal_id,
            "state": session.state,
        }

    def get_status(self, robot_id: str) -> dict:
        session = self.sessions.get(robot_id)
        return {
            "robot_id": session.robot_id,
            "tick_index": session.tick_index,
            "state": session.state,
            "goal_id": session.goal_id,
            "goal_reached": session.goal_reached,
            "last_pose": session.last_pose,
            "last_command": session.last_command,
            "path_preview": session.path_preview,
            "error": session.error,
            "invalid_localization_count": session.invalid_localization_count,
            "predicted_navigation_count": session.predicted_navigation_count,
            "arrival_confirm_count": session.arrival_confirm_count,
            "planner_fail_count": session.planner_fail_count,
            "action_fail_count": session.action_fail_count,
            "recovery_count": session.recovery_count,
            "last_verification": session.last_verification,
            "trusted_pose": session.trusted_pose,
            "predicted_pose": session.predicted_pose,
            "completed_action_count": session.completed_action_count,
            "consistency_anchor_count": session.consistency_anchor_count,
            "trajectory_consistency_enabled": session.trajectory_consistency_enabled,
            "pending_decision_command": session.pending_decision_command,
            "pending_decision_count": session.pending_decision_count,
            "head_scan_stage": session.head_scan_stage,
            "head_scan_reference_pose": session.head_scan_reference_pose,
            "head_scan_left_pose": session.head_scan_left_pose,
            "head_scan_right_pose": session.head_scan_right_pose,
            "head_scan_fused_pose": session.head_scan_fused_pose,
            "planned_path": session.planned_path,
            "path_segment_index": session.path_segment_index,
            "route_edge_index": session.route_edge_index,
            "execution_mode": session.execution_mode,
            "edge_progress_state": session.edge_progress_state,
            "edge_heading_deg": session.edge_heading_deg,
            "next_edge_heading_deg": session.next_edge_heading_deg,
            "node_turn_target_heading_deg": session.node_turn_target_heading_deg,
            "distance_to_edge_end_cm": session.distance_to_edge_end_cm,
            "turn_prepare_active": session.turn_prepare_active,
            "turn_prepare_distance_cm": session.turn_prepare_distance_cm,
            "edge_commit_edge_index": session.edge_commit_edge_index,
            "edge_commit_steps_remaining": session.edge_commit_steps_remaining,
            "edge_commit_total_steps": session.edge_commit_total_steps,
            "edge_commit_target_point": session.edge_commit_target_point,
            "node_scan_edge_index": session.node_scan_edge_index,
            "node_scan_completed_edge_index": session.node_scan_completed_edge_index,
            "control_mode": session.control_mode,
            "alignment_target_yaw_deg": session.alignment_target_yaw_deg,
            "forward_commit_remaining": session.forward_commit_remaining,
            "last_replan_tick": session.last_replan_tick,
            "route_graph_locked_node_ids": session.route_graph_locked_node_ids,
        }

    def tick(
        self,
        robot_id: str,
        localization: dict,
        last_action: dict | None = None,
        image_label: str | None = None,
        image_path: str | None = None,
        received_image_path: str | None = None,
        request_meta: dict | None = None,
    ) -> dict:
        session = self.sessions.get(robot_id)
        session.tick_index += 1
        session.last_localization = localization
        session.last_action_result = last_action
        raw_localization = localization

        if session.goal is None:
            session.state = HostState.IDLE
            command = self.action_policy._command("noop", blocking=False, timeout_ms=0)
            session.last_command = command
            debug = {"planner_status": "no_goal"}
            self._log_tick(
                robot_id,
                session,
                command,
                debug,
                raw_localization=raw_localization,
                filtered_localization=localization,
                image_label=image_label,
                image_path=image_path,
                received_image_path=received_image_path,
                request_meta=request_meta,
            )
            return self._response(session, command, debug)

        session.state = HostState.VERIFYING
        action_failed = self._consume_action_result(session, last_action, localization)
        use_motion_prediction = self._should_use_motion_prediction(session, last_action)
        predicted_pose = None
        if last_action and last_action.get("status") == "done":
            predicted_pose = self._predict_pose(session, last_action)
        if not use_motion_prediction and not self._is_side_head_turn_command(last_action.get("command") if last_action else None):
            predicted_pose = None
        session.predicted_pose = predicted_pose

        session.state = HostState.LOCALIZING
        filtered_localization = self._filter_localization(
            session,
            localization,
            predicted_pose,
            last_action=last_action,
            use_motion_prediction=use_motion_prediction,
        )
        session.last_localization = filtered_localization
        session.last_pose = filtered_localization["pose"]

        filtered_localization, head_scan_command, head_scan_debug = self._continue_head_scan(
            session,
            filtered_localization,
            predicted_pose,
        )
        session.last_localization = filtered_localization
        session.last_pose = filtered_localization["pose"]
        predicted_navigation_active = False
        if head_scan_command is not None:
            session.path_preview = self._current_path_preview(session)
            session.last_command = head_scan_command
            session.error = filtered_localization["reason"]
            session.state = HostState.WAIT_ACTION_DONE
            self._prepare_command_tracking(session, filtered_localization["pose"], head_scan_command)
            self._log_tick(
                robot_id,
                session,
                head_scan_command,
                head_scan_debug,
                raw_localization=raw_localization,
                filtered_localization=filtered_localization,
                image_label=image_label,
                image_path=image_path,
                received_image_path=received_image_path,
                request_meta=request_meta,
            )
            return self._response(session, head_scan_command, head_scan_debug)

        if not filtered_localization.get("observation_valid", filtered_localization["pose"]["valid"]):
            predicted_navigation_active = self._should_continue_predicted_navigation(
                session,
                filtered_localization,
                predicted_pose,
                action_failed=action_failed,
            )
        if not filtered_localization.get("observation_valid", filtered_localization["pose"]["valid"]) and not predicted_navigation_active:
            session.invalid_localization_count += 1
            session.predicted_navigation_count = 0
            session.valid_localization_count = 0
            session.consistency_anchor_count = 0
            session.arrival_confirm_count = self._preserve_arrival_confirm_count(session)
            command, debug = self._start_head_scan(session, filtered_localization, predicted_pose)
            session.path_preview = self._current_path_preview(session)
            session.last_command = command
            session.error = filtered_localization["reason"]
            session.state = HostState.WAIT_ACTION_DONE
            if session.invalid_localization_count >= self.max_invalid_localization_count:
                session.recovery_count += 1
                self._reset_head_scan(session)
                command = self.action_policy._command("stand")
                session.last_command = command
                session.state = HostState.ERROR
                debug["recovery"] = "too_many_invalid_localizations"
                self._update_execution_state(session, command, debug)
            self._prepare_command_tracking(session, filtered_localization["pose"], command)
            self._log_tick(
                robot_id,
                session,
                command,
                debug,
                raw_localization=raw_localization,
                filtered_localization=filtered_localization,
                image_label=image_label,
                image_path=image_path,
                received_image_path=received_image_path,
                request_meta=request_meta,
            )
            return self._response(session, command, debug)

        if predicted_navigation_active:
            session.invalid_localization_count += 1
            session.predicted_navigation_count += 1
            session.valid_localization_count = 0
            session.consistency_anchor_count = 0
            session.arrival_confirm_count = self._preserve_arrival_confirm_count(session)
            filtered_localization = self._as_navigation_localization(filtered_localization)
            filtered_localization["confidence"] = "predicted_navigation"
            filtered_localization["allow_navigation"] = True
            filtered_localization["predicted_navigation_active"] = True
            session.last_localization = filtered_localization
            session.last_pose = filtered_localization["pose"]
        else:
            session.valid_localization_count += 1
            session.invalid_localization_count = 0
            session.predicted_navigation_count = 0
            session.last_valid_pose = dict(filtered_localization["pose"])
            session.trusted_pose = dict(filtered_localization["pose"])
            session.predicted_pose = predicted_pose
            self._reset_head_scan(session)
            if session.completed_action_count >= self.warmup_action_count:
                session.consistency_anchor_count += 1
                if session.consistency_anchor_count >= self.min_anchor_count:
                    session.trajectory_consistency_enabled = True
            else:
                session.consistency_anchor_count = 0
        session.error = None

        session.state = HostState.PLANNING
        replan_info = self._refresh_planned_path(session, filtered_localization["pose"], session.goal)
        self._advance_route_edge(session, filtered_localization["pose"])
        path_preview = self._current_path_preview(session)
        session.path_preview = path_preview
        tracking_context = self._edge_tracking_context(session, filtered_localization, session.goal)

        if tracking_context.get("scan_required"):
            command, debug = self._start_head_scan(
                session,
                filtered_localization,
                predicted_pose,
                scan_reason="node_scan",
            )
            session.path_preview = self._current_path_preview(session)
            session.last_command = command
            session.error = None
            session.state = HostState.WAIT_ACTION_DONE
            self._prepare_command_tracking(session, filtered_localization["pose"], command)
            self._log_tick(
                robot_id,
                session,
                command,
                {
                    **debug,
                    "tracking_segment_index": session.route_edge_index,
                    "tracking_execution_mode": tracking_context["execution_mode"],
                    "tracking_segment_end": tracking_context["segment_end"],
                    "tracking_next_segment_end": tracking_context["next_segment_end"],
                },
                raw_localization=raw_localization,
                filtered_localization=filtered_localization,
                image_label=image_label,
                image_path=image_path,
                received_image_path=received_image_path,
                request_meta=request_meta,
            )
            return self._response(session, command, debug)

        distance_to_goal = self._distance_to_goal(filtered_localization["pose"], session.goal)
        session.last_distance_to_goal = distance_to_goal
        if distance_to_goal <= self.goal_reach_tolerance_cm:
            session.arrival_confirm_count += 1
        elif distance_to_goal <= self.goal_reach_tolerance_cm + 2.0:
            session.arrival_confirm_count = self._preserve_arrival_confirm_count(
                session,
                reference_pose=filtered_localization["pose"],
            )
        else:
            session.arrival_confirm_count = 0
        if session.arrival_confirm_count >= self.arrival_confirm_frames:
            session.goal_reached = True
            session.state = HostState.ARRIVED
            command = self.action_policy._command("stand")
            session.last_command = command
            debug = {
                "distance_to_goal": round(distance_to_goal, 3),
                "heading_error_deg": 0.0,
                "planner_status": "goal_reached_confirmed",
                "arrival_confirm_count": session.arrival_confirm_count,
            }
            self._update_execution_state(session, command, debug)
            self._prepare_command_tracking(session, filtered_localization["pose"], command)
            self._log_tick(
                robot_id,
                session,
                command,
                debug,
                raw_localization=raw_localization,
                filtered_localization=filtered_localization,
                image_label=image_label,
                image_path=image_path,
                received_image_path=received_image_path,
                request_meta=request_meta,
            )
            return self._response(session, command, debug)

        session.state = HostState.DECIDING
        planner_failed = not bool(session.planned_path)
        current_edge = self._current_route_edge(session)
        entry_heading_tolerance_override = None
        entry_path_deviation_tolerance_override = None
        if (
            session.execution_mode == "ENTRY_APPROACH"
            and session.route_edge_index > 0
            and current_edge is not None
            and not self._is_core_route_edge(current_edge[0], current_edge[1])
        ):
            entry_heading_tolerance_override = self.action_policy.reentry_drive_heading_tolerance
            entry_path_deviation_tolerance_override = self.action_policy.reentry_path_deviation_tolerance
        command, debug = self.action_policy.decide(
            filtered_localization,
            session.goal,
            path_preview,
            planner_failed=planner_failed,
            action_failed=action_failed,
            target_heading_deg=tracking_context["target_heading_deg"],
            target_source_override=tracking_context["target_source"],
            target_point=tracking_context["target_point"],
            execution_mode=session.execution_mode,
            control_mode=session.control_mode,
            forward_commit_remaining=session.forward_commit_remaining,
            distance_to_edge_end_cm=tracking_context["distance_to_edge_end_cm"],
            turn_prepare_active=tracking_context["turn_prepare_active"],
            goal_heading_active=tracking_context["goal_heading_active"],
            path_deviation_cm=tracking_context["path_deviation_cm"],
            turn_enter_threshold=self.turn_enter_threshold,
            turn_exit_threshold=self.turn_exit_threshold,
            drive_heading_tolerance=self.drive_heading_tolerance,
            entry_drive_heading_tolerance=entry_heading_tolerance_override,
            entry_path_deviation_tolerance=entry_path_deviation_tolerance_override,
        )
        debug.update(
            {
                "tracking_segment_index": session.route_edge_index,
                "tracking_execution_mode": session.execution_mode,
                "tracking_edge_progress_state": session.edge_progress_state,
                "tracking_target_heading_deg": round(tracking_context["target_heading_deg"], 3)
                if tracking_context["target_heading_deg"] is not None else None,
                "tracking_target_point": tracking_context["target_point"],
                "tracking_replan_reason": replan_info["reason"],
                "tracking_replanned": replan_info["replanned"],
                "tracking_has_segment": tracking_context["has_edge"],
                "tracking_segment_start": tracking_context["segment_start"],
                "tracking_segment_end": tracking_context["segment_end"],
                "tracking_next_segment_start": tracking_context["next_segment_start"],
                "tracking_next_segment_end": tracking_context["next_segment_end"],
                "tracking_distance_to_edge_end_cm": round(tracking_context["distance_to_edge_end_cm"], 3)
                if tracking_context["distance_to_edge_end_cm"] is not None else None,
                "tracking_turn_prepare_active": tracking_context["turn_prepare_active"],
                "path_deviation_cm": round(tracking_context["path_deviation_cm"], 3)
                if tracking_context["path_deviation_cm"] is not None else None,
            }
        )
        command, debug = self._override_corridor_forward_progress(
            filtered_localization["pose"],
            path_preview,
            command,
            debug,
        )
        command, debug = self._guard_forward_motion(
            filtered_localization["pose"],
            command,
            debug,
        )
        command, debug = self._apply_decision_delay(session, command, debug)
        if planner_failed:
            session.planner_fail_count += 1
        else:
            session.planner_fail_count = 0
        if session.planner_fail_count >= self.max_planner_fail_count:
            session.recovery_count += 1
            command = self.action_policy._command("stand")
            debug["recovery"] = "planner_failed_repeatedly"

        session.last_command = command
        self._update_execution_state(session, command, debug)
        session.state = HostState.WAIT_ACTION_DONE
        debug["arrival_confirm_count"] = session.arrival_confirm_count
        debug["invalid_localization_count"] = session.invalid_localization_count
        debug["predicted_navigation_count"] = session.predicted_navigation_count
        debug["planner_fail_count"] = session.planner_fail_count
        debug["action_fail_count"] = session.action_fail_count
        debug["trajectory_consistency_enabled"] = session.trajectory_consistency_enabled
        debug["completed_action_count"] = session.completed_action_count
        debug["predicted_navigation_active"] = predicted_navigation_active
        debug["control_mode_after_command"] = session.control_mode
        debug["forward_commit_remaining_after_command"] = session.forward_commit_remaining
        debug["alignment_target_yaw_deg"] = round(session.alignment_target_yaw_deg, 3) \
            if session.alignment_target_yaw_deg is not None else None

        if session.action_fail_count >= self.max_action_fail_count:
            session.recovery_count += 1
            command = self.action_policy._command("stand")
            session.last_command = command
            session.state = HostState.ERROR
            debug["recovery"] = "too_many_action_failures"
            self._update_execution_state(session, command, debug)

        debug["control_mode_after_command"] = session.control_mode
        debug["forward_commit_remaining_after_command"] = session.forward_commit_remaining
        debug["alignment_target_yaw_deg"] = round(session.alignment_target_yaw_deg, 3) \
            if session.alignment_target_yaw_deg is not None else None

        self._prepare_command_tracking(session, filtered_localization["pose"], command)
        self._log_tick(
            robot_id,
            session,
            command,
            debug,
            raw_localization=raw_localization,
            filtered_localization=filtered_localization,
            image_label=image_label,
            image_path=image_path,
            received_image_path=received_image_path,
            request_meta=request_meta,
        )
        return self._response(session, command, debug)

    def tick_open_loop_batch(
        self,
        robot_id: str,
        scan_localizations: list[dict],
        last_actions: list[dict] | None = None,
        max_batch_size: int | None = None,
        image_label: str | None = None,
        request_meta: dict | None = None,
    ) -> dict:
        session = self.sessions.get(robot_id)
        session.tick_index += 1
        executed_actions = list(last_actions or [])
        session.last_action_result = executed_actions[-1] if executed_actions else None

        if session.goal is None:
            session.state = HostState.IDLE
            command = self.action_policy._command("noop", blocking=False, timeout_ms=0)
            session.last_command = command
            debug = {
                "planner_status": "no_goal",
                "aggressive_open_loop": True,
                "executed_action_count": len(executed_actions),
            }
            self.logger.log(
                "batch_tick",
                {
                    "robot_id": robot_id,
                    "tick_index": session.tick_index,
                    "image_label": image_label,
                    "request_meta": request_meta or {},
                    "state": session.state,
                    "goal_id": session.goal_id,
                    "goal": session.goal,
                    "executed_actions": executed_actions,
                    "scan_localizations": scan_localizations,
                    "command": command,
                    "action_batch": [],
                    "debug": debug,
                },
            )
            return self._batch_response(session, command, [], debug)

        session.state = HostState.VERIFYING
        action_failed = self._consume_action_results(session, executed_actions)
        predicted_pose = self._predict_pose_for_actions(session, executed_actions)
        session.predicted_pose = predicted_pose

        fused_localization = self._build_batch_boundary_localization(
            scan_localizations,
            predicted_pose,
        )
        session.last_localization = fused_localization
        session.last_pose = fused_localization["pose"]

        observation_valid = fused_localization.get(
            "observation_valid",
            fused_localization["pose"]["valid"],
        )
        if observation_valid:
            session.valid_localization_count += 1
            session.invalid_localization_count = 0
            session.predicted_navigation_count = 0
            session.last_valid_pose = dict(fused_localization["pose"])
            session.trusted_pose = dict(fused_localization["pose"])
            session.error = None
            self._reset_head_scan(session)
        else:
            session.invalid_localization_count += 1
            session.valid_localization_count = 0
            session.predicted_navigation_count = 0
            session.error = fused_localization.get("reason")

        if not fused_localization["pose"]["valid"]:
            session.state = HostState.ERROR
            session.path_preview = []
            command = self.action_policy._command("stand")
            session.last_command = command
            debug = {
                "planner_status": "batch_boundary_localization_failed",
                "aggressive_open_loop": True,
                "executed_action_count": len(executed_actions),
                "action_failed": action_failed,
                "predicted_pose": predicted_pose,
                "observation_valid": observation_valid,
                "boundary_localization_reason": fused_localization.get("reason"),
            }
            self.logger.log(
                "batch_tick",
                {
                    "robot_id": robot_id,
                    "tick_index": session.tick_index,
                    "image_label": image_label,
                    "request_meta": request_meta or {},
                    "state": session.state,
                    "goal_id": session.goal_id,
                    "goal": session.goal,
                    "executed_actions": executed_actions,
                    "scan_localizations": scan_localizations,
                    "fused_localization": fused_localization,
                    "command": command,
                    "action_batch": [],
                    "debug": debug,
                },
            )
            return self._batch_response(session, command, [], debug)

        session.state = HostState.PLANNING
        replan_info = self._refresh_planned_path(session, fused_localization["pose"], session.goal)
        self._advance_route_edge(session, fused_localization["pose"])
        session.node_scan_completed_edge_index = session.route_edge_index
        session.path_preview = self._current_path_preview(session)

        distance_to_goal = self._distance_to_goal(fused_localization["pose"], session.goal)
        session.last_distance_to_goal = distance_to_goal
        if distance_to_goal <= self.goal_reach_tolerance_cm:
            session.arrival_confirm_count += 1
        else:
            session.arrival_confirm_count = 0
        if session.arrival_confirm_count >= self.arrival_confirm_frames:
            session.goal_reached = True
            session.state = HostState.ARRIVED
            command = self.action_policy._command("stand")
            session.last_command = command
            debug = {
                "planner_status": "goal_reached_confirmed",
                "aggressive_open_loop": True,
                "distance_to_goal": round(distance_to_goal, 3),
                "executed_action_count": len(executed_actions),
                "boundary_localization_reason": fused_localization.get("reason"),
                "observation_valid": observation_valid,
            }
            self.logger.log(
                "batch_tick",
                {
                    "robot_id": robot_id,
                    "tick_index": session.tick_index,
                    "image_label": image_label,
                    "request_meta": request_meta or {},
                    "state": session.state,
                    "goal_id": session.goal_id,
                    "goal": session.goal,
                    "executed_actions": executed_actions,
                    "scan_localizations": scan_localizations,
                    "fused_localization": fused_localization,
                    "command": command,
                    "action_batch": [],
                    "debug": debug,
                },
            )
            return self._batch_response(session, command, [], debug)

        requested_batch_size = int(max_batch_size or SYSTEM_CONFIG["aggressive_batch_size"])
        requested_batch_size = max(1, min(int(SYSTEM_CONFIG["aggressive_batch_size"]), requested_batch_size))
        session.state = HostState.DECIDING
        action_batch, batch_plan = self._plan_aggressive_action_batch(
            session,
            fused_localization,
            requested_batch_size,
        )
        command = action_batch[0] if action_batch else self.action_policy._command("stand")
        session.last_command = action_batch[-1] if action_batch else command
        session.pose_at_last_command = dict(fused_localization["pose"])
        session.state = HostState.WAIT_ACTION_DONE if action_batch else HostState.ERROR

        debug = {
            "planner_status": "ok" if action_batch else "empty_batch",
            "aggressive_open_loop": True,
            "requested_batch_size": requested_batch_size,
            "batch_size": len(action_batch),
            "batch_stop_reason": batch_plan["stop_reason"],
            "batch_predicted_end_pose": batch_plan["predicted_end_pose"],
            "batch_preview_after": batch_plan["preview_after_batch"],
            "executed_action_count": len(executed_actions),
            "action_failed": action_failed,
            "predicted_pose": predicted_pose,
            "observation_valid": observation_valid,
            "boundary_localization_reason": fused_localization.get("reason"),
            "tracking_replan_reason": replan_info["reason"],
            "tracking_replanned": replan_info["replanned"],
            "distance_to_goal": round(distance_to_goal, 3),
        }
        self.logger.log(
            "batch_tick",
            {
                "robot_id": robot_id,
                "tick_index": session.tick_index,
                "image_label": image_label,
                "request_meta": request_meta or {},
                "state": session.state,
                "goal_id": session.goal_id,
                "goal": session.goal,
                "executed_actions": executed_actions,
                "scan_localizations": scan_localizations,
                "fused_localization": fused_localization,
                "command": command,
                "action_batch": action_batch,
                "debug": debug,
                "path_preview": session.path_preview,
                "planned_path": session.planned_path,
                "path_segment_index": session.route_edge_index,
                "route_edge_index": session.route_edge_index,
                "execution_mode": session.execution_mode,
                "control_mode": session.control_mode,
            },
        )
        return self._batch_response(session, command, action_batch, debug)

    def _plan_full_path(self, session, pose: dict, goal: dict) -> dict:
        path_goal = self._planned_path_goal(goal)
        required_waypoints = self._plan_required_waypoints(goal)
        direct_path_distance = self._distance_between_points(pose, path_goal)
        if (
            direct_path_distance <= self.action_policy.final_approach_direct_distance + 25.0
            and self.environment.is_segment_collision_free(
                (pose["x"], pose["y"]),
                (path_goal["x"], path_goal["y"]),
                robot_radius=20.0,
            )
        ):
            session.route_graph_locked_node_ids = []
            return {
                "path": [
                    {
                        "x": float(pose["x"]),
                        "y": float(pose["y"]),
                    },
                    {
                        "x": float(path_goal["x"]),
                        "y": float(path_goal["y"]),
                    },
                ],
                "used_route_graph": False,
                "route_graph_node_ids": [],
                "route_graph_restricted": False,
            }
        allowed_route_node_ids = (
            set(session.route_graph_locked_node_ids)
            if session.route_graph_locked_node_ids
            else None
        )
        plan_result = self.planner.plan_with_metadata(
            (pose["x"], pose["y"]),
            (path_goal["x"], path_goal["y"]),
            required_waypoints=required_waypoints,
            allowed_route_node_ids=allowed_route_node_ids,
        )
        if not plan_result["path"] and allowed_route_node_ids is not None:
            plan_result = self.planner.plan_with_metadata(
                (pose["x"], pose["y"]),
                (path_goal["x"], path_goal["y"]),
                required_waypoints=required_waypoints,
                allowed_route_node_ids=None,
            )
        if plan_result["used_route_graph"] and plan_result["route_graph_node_ids"]:
            session.route_graph_locked_node_ids = [
                int(node_id)
                for node_id in plan_result["route_graph_node_ids"]
            ]
        if not plan_result["path"]:
            return {
                **plan_result,
                "path": [],
            }
        return {
            **plan_result,
            "path": [
                {
                    "x": float(point["x"]),
                    "y": float(point["y"]),
                }
                for point in plan_result["path"]
            ],
        }

    @staticmethod
    def _planned_path_goal(goal: dict) -> dict:
        final_wait_point = goal.get("final_wait_point")
        if final_wait_point is not None:
            return {
                "x": float(final_wait_point["x"]),
                "y": float(final_wait_point["y"]),
            }
        return {
            "x": float(goal["x"]),
            "y": float(goal["y"]),
        }

    @staticmethod
    def _plan_required_waypoints(goal: dict) -> list[dict]:
        path_goal = NavigationService._planned_path_goal(goal)
        waypoints = [
            {
                "x": float(point["x"]),
                "y": float(point["y"]),
            }
            for point in (goal.get("approach_checkpoints") or [])
        ]
        return [
            point
            for point in waypoints
            if math.hypot(point["x"] - path_goal["x"], point["y"] - path_goal["y"]) > 1.0
        ]

    def _refresh_planned_path(self, session, pose: dict, goal: dict) -> dict:
        need_replan = False
        reason = "keep_existing_path"
        current_edge = self._current_route_edge(session)
        path_goal = self._planned_path_goal(goal)
        direct_path_distance = self._distance_between_points(pose, path_goal)
        direct_path_available = (
            direct_path_distance <= self.action_policy.final_approach_direct_distance + 25.0
            and self.environment.is_segment_collision_free(
                (pose["x"], pose["y"]),
                (path_goal["x"], path_goal["y"]),
                robot_radius=20.0,
            )
        )

        if direct_path_available:
            if len(session.planned_path) < 2:
                need_replan = True
                reason = "goal_shortcut"
            elif current_edge is not None:
                edge_start, edge_end = current_edge
                if self._distance_between_points(edge_end, path_goal) > direct_path_distance + 8.0:
                    need_replan = True
                    reason = "goal_shortcut"
        if not need_replan and len(session.planned_path) < 2:
            need_replan = True
            reason = "path_missing"
        elif not need_replan and current_edge is None:
            need_replan = True
            reason = "path_exhausted"
        elif not need_replan and session.execution_mode == "EDGE_COMMIT" and session.edge_commit_steps_remaining > 0:
            return {
                "replanned": False,
                "reason": "edge_commit_hold",
            }
        elif not need_replan:
            edge_start, edge_end = current_edge
            path_deviation = self._point_segment_distance(pose, edge_start, edge_end)
            if path_deviation > self.path_deviation_replan_cm:
                need_replan = True
                reason = "path_deviation_too_large"
            elif not self.environment.is_segment_collision_free(
                (edge_start["x"], edge_start["y"]),
                (edge_end["x"], edge_end["y"]),
                robot_radius=20.0,
            ):
                need_replan = True
                reason = "edge_blocked"

        if not need_replan:
            return {
                "replanned": False,
                "reason": reason,
            }

        ticks_since_replan = session.tick_index - session.last_replan_tick
        if (
            reason not in {"path_missing", "path_exhausted", "goal_shortcut"}
            and len(session.planned_path) >= 2
            and ticks_since_replan < self.replan_interval_ticks
        ):
            return {
                "replanned": False,
                "reason": f"{reason}_deferred",
            }

        plan_result = self._plan_full_path(session, pose, goal)
        session.planned_path = plan_result["path"]
        session.path_segment_index = 0
        session.route_edge_index = 0
        session.edge_commit_edge_index = -1
        session.edge_commit_steps_remaining = 0
        session.edge_commit_total_steps = 0
        session.edge_commit_target_point = None
        session.node_scan_edge_index = -1
        session.node_scan_completed_edge_index = -1
        session.last_replan_tick = session.tick_index
        if session.planned_path:
            self._advance_route_edge(session, pose)
            return {
                "replanned": True,
                "reason": reason,
                "used_route_graph": plan_result["used_route_graph"],
                "route_graph_locked_node_ids": list(session.route_graph_locked_node_ids),
            }
        return {
            "replanned": True,
            "reason": "planner_failed",
            "used_route_graph": False,
            "route_graph_locked_node_ids": list(session.route_graph_locked_node_ids),
        }

    def _advance_route_edge(self, session, pose: dict) -> None:
        while True:
            current_edge = self._current_route_edge(session)
            if current_edge is None:
                break
            edge_start, edge_end = current_edge
            distance_to_end = self._distance_between_points(pose, edge_end)
            projection_ratio = self._segment_projection_ratio(pose, edge_start, edge_end)
            next_edge = self._next_route_edge(session)
            if (
                next_edge is not None
                and self._is_core_route_edge(edge_start, edge_end)
                and self._edge_transition_requires_turn(
                    self._segment_heading_deg(edge_start, edge_end),
                    self._segment_heading_deg(next_edge[0], next_edge[1]),
                )
                and distance_to_end <= session.turn_prepare_distance_cm
                and session.node_scan_completed_edge_index != session.route_edge_index
            ):
                break
            if distance_to_end <= self.waypoint_reach_cm:
                session.route_edge_index += 1
                session.path_segment_index = session.route_edge_index
                session.edge_commit_edge_index = -1
                session.edge_commit_steps_remaining = 0
                session.edge_commit_total_steps = 0
                session.edge_commit_target_point = None
                session.node_scan_edge_index = -1
                session.node_scan_completed_edge_index = -1
                continue
            break

    def _edge_tracking_context(self, session, localization: dict, goal: dict) -> dict:
        pose = localization["pose"]
        current_edge = self._current_route_edge(session)
        next_edge = self._next_route_edge(session)
        goal_dx = goal["x"] - pose["x"]
        goal_dy = goal["y"] - pose["y"]
        distance_to_goal = math.hypot(goal_dx, goal_dy)
        goal_heading_active = False
        execution_mode = "ENTRY_APPROACH"
        edge_progress_state = None

        if distance_to_goal <= self.action_policy.final_approach_sticky_distance:
            current_edge = None
        elif (
            distance_to_goal <= self.action_policy.final_approach_direct_distance
            and self.environment.is_segment_collision_free(
                (pose["x"], pose["y"]),
                (goal["x"], goal["y"]),
                robot_radius=20.0,
            )
        ):
            current_edge = None

        if current_edge is None:
            target_point = {
                "x": float(goal["x"]),
                "y": float(goal["y"]),
            }
            target_heading_deg = math.degrees(math.atan2(goal_dy, goal_dx))
            if distance_to_goal <= self.action_policy.final_yaw_align_distance:
                target_heading_deg = goal.get("desired_yaw_deg", target_heading_deg)
                goal_heading_active = goal.get("desired_yaw_deg") is not None
            execution_mode = "FINAL_APPROACH"
            session.execution_mode = execution_mode
            session.edge_progress_state = None
            session.edge_heading_deg = None
            session.next_edge_heading_deg = None
            session.node_turn_target_heading_deg = target_heading_deg
            session.distance_to_edge_end_cm = None
            session.turn_prepare_active = False
            return {
                "target_heading_deg": target_heading_deg,
                "target_source": "desired_yaw" if goal_heading_active else "goal_direct",
                "target_point": target_point,
                "has_edge": False,
                "segment_start": None,
                "segment_end": None,
                "next_segment_start": None,
                "next_segment_end": None,
                "path_deviation_cm": None,
                "distance_to_edge_end_cm": None,
                "turn_prepare_active": False,
                "goal_heading_active": goal_heading_active,
            }

        edge_start, edge_end = current_edge
        distance_to_edge_end = self._distance_between_points(pose, edge_end)
        edge_heading_deg = self._segment_heading_deg(edge_start, edge_end)
        next_edge_heading_deg = None
        turn_prepare_active = False
        if next_edge is not None:
            next_edge_heading_deg = self._segment_heading_deg(next_edge[0], next_edge[1])

        core_edge = self._is_core_route_edge(edge_start, edge_end)
        edge_turn_required = (
            next_edge_heading_deg is not None
            and self._edge_transition_requires_turn(edge_heading_deg, next_edge_heading_deg)
        )
        if (
            core_edge
            and edge_turn_required
            and distance_to_edge_end <= session.turn_prepare_distance_cm
        ):
            turn_prepare_active = True
            if session.node_scan_completed_edge_index != session.route_edge_index:
                session.execution_mode = "NODE_SCAN"
                session.edge_progress_state = "node_scan_pending"
                session.edge_heading_deg = edge_heading_deg
                session.next_edge_heading_deg = next_edge_heading_deg
                session.node_turn_target_heading_deg = next_edge_heading_deg
                session.distance_to_edge_end_cm = distance_to_edge_end
                session.turn_prepare_active = True
                return {
                    "target_heading_deg": next_edge_heading_deg,
                    "target_source": "node_scan",
                    "target_point": {
                        "x": float(edge_end["x"]),
                        "y": float(edge_end["y"]),
                    },
                    "has_edge": True,
                    "segment_start": {"x": round(edge_start["x"], 3), "y": round(edge_start["y"], 3)},
                    "segment_end": {"x": round(edge_end["x"], 3), "y": round(edge_end["y"], 3)},
                    "next_segment_start": {
                        "x": round(next_edge[0]["x"], 3),
                        "y": round(next_edge[0]["y"], 3),
                    },
                    "next_segment_end": {
                        "x": round(next_edge[1]["x"], 3),
                        "y": round(next_edge[1]["y"], 3),
                    },
                    "path_deviation_cm": self._point_segment_distance(pose, edge_start, edge_end),
                    "distance_to_edge_end_cm": distance_to_edge_end,
                    "turn_prepare_active": True,
                    "goal_heading_active": False,
                    "scan_required": session.head_scan_stage is None,
                    "execution_mode": "NODE_SCAN",
                }

            if distance_to_edge_end > self.waypoint_reach_cm:
                execution_mode = "EDGE_COMMIT"
                edge_progress_state = "node_entry_finish"
                target_heading_deg = self._heading_to_point(pose, edge_end)
                target_point = {
                    "x": float(edge_end["x"]),
                    "y": float(edge_end["y"]),
                }
                if session.edge_commit_edge_index != session.route_edge_index:
                    self._start_edge_commit(session, edge_end, distance_to_edge_end)
                if session.edge_commit_steps_remaining <= 0:
                    session.edge_commit_steps_remaining = 1
                    session.edge_commit_total_steps = max(session.edge_commit_total_steps, 1)
            else:
                heading_to_next = abs(self._normalize_angle(next_edge_heading_deg - pose["yaw_deg"]))
                if heading_to_next > self.turn_exit_threshold:
                    execution_mode = "NODE_TURN"
                    edge_progress_state = "node_align"
                    target_heading_deg = next_edge_heading_deg
                    target_point = {
                        "x": float(next_edge[1]["x"]),
                        "y": float(next_edge[1]["y"]),
                    }
                else:
                    session.route_edge_index += 1
                    session.path_segment_index = session.route_edge_index
                    session.edge_commit_edge_index = -1
                    session.edge_commit_steps_remaining = 0
                    session.edge_commit_total_steps = 0
                    session.edge_commit_target_point = None
                    session.node_scan_edge_index = -1
                    session.node_scan_completed_edge_index = -1
                    return self._edge_tracking_context(session, localization, goal)
        elif core_edge:
            if session.edge_commit_edge_index != session.route_edge_index:
                self._start_edge_commit(session, edge_end, distance_to_edge_end)
            execution_mode = "EDGE_COMMIT"
            edge_progress_state = "commit"
            target_heading_deg = self._heading_to_point(pose, edge_end)
            target_point = {
                "x": float(edge_end["x"]),
                "y": float(edge_end["y"]),
            }
        else:
            target_source = "route_edge"
            if next_edge is not None:
                turn_prepare_active = distance_to_edge_end <= session.turn_prepare_distance_cm
            next_edge_is_core = next_edge is not None and self._is_core_route_edge(next_edge[0], next_edge[1])
            if next_edge_is_core and edge_turn_required and turn_prepare_active:
                if session.node_scan_completed_edge_index != session.route_edge_index:
                    session.execution_mode = "NODE_SCAN"
                    session.edge_progress_state = "entry_node_scan_pending"
                    session.edge_heading_deg = edge_heading_deg
                    session.next_edge_heading_deg = next_edge_heading_deg
                    session.node_turn_target_heading_deg = next_edge_heading_deg
                    session.distance_to_edge_end_cm = distance_to_edge_end
                    session.turn_prepare_active = True
                    return {
                        "target_heading_deg": next_edge_heading_deg,
                        "target_source": "entry_node_scan",
                        "target_point": {
                            "x": float(edge_end["x"]),
                            "y": float(edge_end["y"]),
                        },
                        "has_edge": True,
                        "segment_start": {"x": round(edge_start["x"], 3), "y": round(edge_start["y"], 3)},
                        "segment_end": {"x": round(edge_end["x"], 3), "y": round(edge_end["y"], 3)},
                        "next_segment_start": {
                            "x": round(next_edge[0]["x"], 3),
                            "y": round(next_edge[0]["y"], 3),
                        },
                        "next_segment_end": {
                            "x": round(next_edge[1]["x"], 3),
                            "y": round(next_edge[1]["y"], 3),
                        },
                        "path_deviation_cm": self._point_segment_distance(pose, edge_start, edge_end),
                        "distance_to_edge_end_cm": distance_to_edge_end,
                        "turn_prepare_active": True,
                        "goal_heading_active": False,
                        "scan_required": session.head_scan_stage is None,
                        "execution_mode": "NODE_SCAN",
                    }
                if distance_to_edge_end <= self.waypoint_reach_cm:
                    heading_to_next = abs(self._normalize_angle(next_edge_heading_deg - pose["yaw_deg"]))
                    if heading_to_next > self.turn_exit_threshold:
                        execution_mode = "NODE_TURN"
                        edge_progress_state = "entry_node_align"
                        target_heading_deg = next_edge_heading_deg
                        target_point = {
                            "x": float(next_edge[1]["x"]),
                            "y": float(next_edge[1]["y"]),
                        }
                    else:
                        session.route_edge_index += 1
                        session.path_segment_index = session.route_edge_index
                        session.edge_commit_edge_index = -1
                        session.edge_commit_steps_remaining = 0
                        session.edge_commit_total_steps = 0
                        session.edge_commit_target_point = None
                        session.node_scan_edge_index = -1
                        session.node_scan_completed_edge_index = -1
                        return self._edge_tracking_context(session, localization, goal)
                else:
                    target_heading_deg = self._heading_to_point(pose, edge_end)
                    edge_progress_state = "entry_finish"
                    target_point = {
                        "x": float(edge_end["x"]),
                        "y": float(edge_end["y"]),
                    }
                    execution_mode = "EDGE_COMMIT"
                    if session.edge_commit_edge_index != session.route_edge_index:
                        self._start_edge_commit(session, edge_end, distance_to_edge_end)
                    if session.edge_commit_steps_remaining <= 0:
                        session.edge_commit_steps_remaining = 1
                        session.edge_commit_total_steps = max(session.edge_commit_total_steps, 1)
            else:
                target_heading_deg = edge_heading_deg
                if turn_prepare_active and next_edge_heading_deg is not None:
                    blend_ratio = self._turn_prepare_blend_ratio(distance_to_edge_end, session.turn_prepare_distance_cm)
                    target_heading_deg = self._blend_turn_heading(edge_heading_deg, next_edge_heading_deg, blend_ratio)
                    edge_progress_state = "prepare_turn"
                    heading_to_next = abs(self._normalize_angle(next_edge_heading_deg - pose["yaw_deg"]))
                    if distance_to_edge_end <= self.waypoint_reach_cm and heading_to_next > self.turn_enter_threshold:
                        execution_mode = "NODE_TURN"
                        target_heading_deg = next_edge_heading_deg
                else:
                    edge_progress_state = "cruise"
                target_point = self._segment_lookahead_point(pose, edge_start, edge_end, self.lookahead_distance_cm)
                if not turn_prepare_active:
                    target_heading_deg = self._heading_to_point(pose, target_point)
                if session.route_edge_index > 0:
                    target_point, target_heading_deg, target_source = self._resolve_entry_target(
                        pose,
                        edge_start,
                        edge_end,
                        target_point,
                        target_heading_deg,
                    )

        session.execution_mode = execution_mode
        session.edge_progress_state = edge_progress_state
        session.edge_heading_deg = edge_heading_deg
        session.next_edge_heading_deg = next_edge_heading_deg
        session.node_turn_target_heading_deg = next_edge_heading_deg if execution_mode == "NODE_TURN" else target_heading_deg
        session.distance_to_edge_end_cm = distance_to_edge_end
        session.turn_prepare_active = turn_prepare_active
        return {
            "target_heading_deg": target_heading_deg,
            "target_source": (
                "edge_commit" if execution_mode == "EDGE_COMMIT"
                else target_source if not turn_prepare_active
                else "turn_prepare_blend"
            ),
            "target_point": target_point,
            "has_edge": True,
            "segment_start": {
                "x": round(edge_start["x"], 3),
                "y": round(edge_start["y"], 3),
            },
            "segment_end": {
                "x": round(edge_end["x"], 3),
                "y": round(edge_end["y"], 3),
            },
            "next_segment_start": {
                "x": round(next_edge[0]["x"], 3),
                "y": round(next_edge[0]["y"], 3),
            } if next_edge is not None else None,
            "next_segment_end": {
                "x": round(next_edge[1]["x"], 3),
                "y": round(next_edge[1]["y"], 3),
            } if next_edge is not None else None,
            "path_deviation_cm": self._point_segment_distance(pose, edge_start, edge_end),
            "distance_to_edge_end_cm": distance_to_edge_end,
            "turn_prepare_active": turn_prepare_active,
            "goal_heading_active": False,
            "scan_required": False,
            "execution_mode": execution_mode,
        }

    @staticmethod
    def _current_route_edge(session) -> tuple[dict, dict] | None:
        if len(session.planned_path) < 2:
            return None
        if session.route_edge_index >= len(session.planned_path) - 1:
            return None
        return (
            session.planned_path[session.route_edge_index],
            session.planned_path[session.route_edge_index + 1],
        )

    @staticmethod
    def _next_route_edge(session) -> tuple[dict, dict] | None:
        if len(session.planned_path) < 3:
            return None
        if session.route_edge_index + 1 >= len(session.planned_path) - 1:
            return None
        return (
            session.planned_path[session.route_edge_index + 1],
            session.planned_path[session.route_edge_index + 2],
        )

    @staticmethod
    def _current_path_preview(session, preview_points: int = 2) -> list[dict]:
        if len(session.planned_path) < 2:
            return []
        start_index = min(session.route_edge_index + 1, len(session.planned_path))
        end_index = min(start_index + preview_points, len(session.planned_path))
        return [
            {
                "x": float(point["x"]),
                "y": float(point["y"]),
            }
            for point in session.planned_path[start_index:end_index]
        ]

    def _start_edge_commit(self, session, edge_end: dict, distance_to_edge_end_cm: float) -> None:
        remaining_distance = max(0.0, distance_to_edge_end_cm - session.turn_prepare_distance_cm)
        estimated_steps = int(math.floor(remaining_distance / max(1e-6, self.open_loop_forward_step_cm)))
        session.edge_commit_edge_index = session.route_edge_index
        session.edge_commit_steps_remaining = max(0, estimated_steps)
        session.edge_commit_total_steps = session.edge_commit_steps_remaining
        session.edge_commit_target_point = {
            "x": float(edge_end["x"]),
            "y": float(edge_end["y"]),
        }

    def _build_core_route_points(self) -> set[tuple[float, float]]:
        points = set()
        for node in self.planner.route_graph["nodes"].values():
            points.add(self._route_point_key(node))
        for edges in self.planner.route_graph["adjacency"].values():
            for edge in edges:
                for point in edge.get("via", []):
                    points.add(self._route_point_key(point))
        return points

    @staticmethod
    def _route_point_key(point: dict) -> tuple[float, float]:
        return (round(float(point["x"]), 3), round(float(point["y"]), 3))

    def _is_core_route_edge(self, edge_start: dict, edge_end: dict) -> bool:
        return (
            self._route_point_key(edge_start) in self._core_route_points
            and self._route_point_key(edge_end) in self._core_route_points
        )

    def _edge_transition_requires_turn(self, current_heading_deg: float, next_heading_deg: float) -> bool:
        heading_delta = abs(self._normalize_angle(next_heading_deg - current_heading_deg))
        return heading_delta > self.turn_exit_threshold

    @staticmethod
    def _goal_tag_visible(localization: dict, goal: dict) -> bool:
        target_tag_id = goal.get("target_tag_id")
        if target_tag_id is None:
            return False
        return int(target_tag_id) in {int(tag_id) for tag_id in localization.get("tag_ids", [])}

    def _segment_lookahead_point(
        self,
        pose: dict,
        segment_start: dict,
        segment_end: dict,
        lookahead_distance_cm: float,
    ) -> dict:
        ratio = self._segment_projection_ratio(pose, segment_start, segment_end)
        segment_dx = segment_end["x"] - segment_start["x"]
        segment_dy = segment_end["y"] - segment_start["y"]
        segment_length = math.hypot(segment_dx, segment_dy)
        if segment_length < 1e-6:
            return {
                "x": float(segment_end["x"]),
                "y": float(segment_end["y"]),
            }

        advance_ratio = lookahead_distance_cm / segment_length
        target_ratio = max(0.0, min(1.0, ratio + advance_ratio))
        return {
            "x": float(segment_start["x"] + target_ratio * segment_dx),
            "y": float(segment_start["y"] + target_ratio * segment_dy),
        }

    def _resolve_entry_target(
        self,
        pose: dict,
        segment_start: dict,
        segment_end: dict,
        target_point: dict,
        target_heading_deg: float,
    ) -> tuple[dict, float, str]:
        if self.environment.is_segment_collision_free(
            (pose["x"], pose["y"]),
            (target_point["x"], target_point["y"]),
            robot_radius=20.0,
        ):
            return target_point, target_heading_deg, "route_edge"
        if self.environment.is_segment_collision_free(
            (pose["x"], pose["y"]),
            (segment_start["x"], segment_start["y"]),
            robot_radius=20.0,
        ):
            intercept_heading_deg = math.degrees(
                math.atan2(
                    segment_start["y"] - pose["y"],
                    segment_start["x"] - pose["x"],
                )
            )
            return {
                "x": float(segment_start["x"]),
                "y": float(segment_start["y"]),
            }, intercept_heading_deg, "segment_entry"
        return target_point, target_heading_deg, "route_edge"

    @staticmethod
    def _turn_prepare_blend_ratio(distance_to_edge_end_cm: float, turn_prepare_distance_cm: float) -> float:
        if turn_prepare_distance_cm <= 1e-6:
            return 1.0
        return max(0.0, min(1.0, (turn_prepare_distance_cm - distance_to_edge_end_cm) / turn_prepare_distance_cm))

    def _blend_turn_heading(self, current_heading_deg: float, next_heading_deg: float, blend_ratio: float) -> float:
        heading_delta = self._normalize_angle(next_heading_deg - current_heading_deg)
        return self._normalize_angle(current_heading_deg + heading_delta * blend_ratio)

    @staticmethod
    def _segment_projection_ratio(point: dict, segment_start: dict, segment_end: dict) -> float:
        segment_dx = segment_end["x"] - segment_start["x"]
        segment_dy = segment_end["y"] - segment_start["y"]
        segment_length_sq = segment_dx * segment_dx + segment_dy * segment_dy
        if segment_length_sq < 1e-6:
            return 0.0
        return (
            (point["x"] - segment_start["x"]) * segment_dx
            + (point["y"] - segment_start["y"]) * segment_dy
        ) / segment_length_sq

    @staticmethod
    def _point_segment_distance(point: dict, segment_start: dict, segment_end: dict) -> float:
        ratio = NavigationService._segment_projection_ratio(point, segment_start, segment_end)
        clamped_ratio = max(0.0, min(1.0, ratio))
        closest_x = segment_start["x"] + (segment_end["x"] - segment_start["x"]) * clamped_ratio
        closest_y = segment_start["y"] + (segment_end["y"] - segment_start["y"]) * clamped_ratio
        return math.hypot(point["x"] - closest_x, point["y"] - closest_y)

    @staticmethod
    def _segment_heading_deg(segment_start: dict, segment_end: dict) -> float:
        return math.degrees(
            math.atan2(
                segment_end["y"] - segment_start["y"],
                segment_end["x"] - segment_start["x"],
            )
        )

    @staticmethod
    def _heading_to_point(source_point: dict, target_point: dict) -> float:
        return math.degrees(
            math.atan2(
                target_point["y"] - source_point["y"],
                target_point["x"] - source_point["x"],
            )
        )

    @staticmethod
    def _distance_between_points(point_a: dict, point_b: dict) -> float:
        return math.hypot(point_b["x"] - point_a["x"], point_b["y"] - point_a["y"])

    def _consume_action_results(self, session, actions: list[dict]) -> bool:
        if not actions:
            session.last_verification = None
            return False

        action_failed = False
        placeholder_localization = {"pose": {"valid": True}}
        for action in actions:
            if not action:
                continue
            if action.get("status") in {"failed", "timeout", "rejected"}:
                action_failed = True
            self._consume_action_result(session, action, placeholder_localization)
        return action_failed

    def _should_continue_predicted_navigation(
        self,
        session,
        localization: dict,
        predicted_pose: dict | None,
        action_failed: bool,
    ) -> bool:
        if localization.get("allow_navigation") is not True:
            return False
        if predicted_pose is None:
            return False
        if action_failed:
            return False
        if session.head_scan_stage is not None:
            return False
        if session.execution_mode == "EDGE_COMMIT":
            return session.edge_commit_steps_remaining > 0
        if session.predicted_navigation_count >= self.max_predicted_navigation_count:
            return False
        if session.execution_mode != "ENTRY_APPROACH":
            return False
        if session.distance_to_edge_end_cm is not None and session.distance_to_edge_end_cm <= 25.0:
            return False
        if session.turn_prepare_active:
            return False
        if session.distance_to_edge_end_cm is not None and session.distance_to_edge_end_cm <= session.turn_prepare_distance_cm + 5.0:
            return False
        if session.alignment_target_yaw_deg is None:
            return False
        heading_error = abs(self._normalize_angle(session.alignment_target_yaw_deg - predicted_pose["yaw_deg"]))
        if heading_error > self.drive_heading_tolerance:
            return False
        return True

    def _predict_pose_for_actions(self, session, actions: list[dict]) -> dict | None:
        base_pose = session.pose_at_last_command or session.trusted_pose or session.last_valid_pose or session.last_pose
        if base_pose is None:
            return None

        predicted_pose = dict(base_pose)
        if not actions:
            return predicted_pose

        for action in actions:
            if not action or action.get("status") != "done":
                continue
            predicted_pose = self._project_pose_with_command(predicted_pose, action.get("command"))
        return predicted_pose

    def _build_batch_boundary_localization(
        self,
        scan_localizations: list[dict],
        predicted_pose: dict | None,
    ) -> dict:
        entries = []
        for index, entry in enumerate(scan_localizations):
            localization = entry.get("localization", entry)
            label = entry.get("scan_label", f"scan_{index}")
            entries.append((label, localization))

        valid_entries = [
            (label, localization)
            for label, localization in entries
            if localization.get("pose", {}).get("valid")
        ]
        summary = [
            {
                "scan_label": label,
                "valid": localization.get("pose", {}).get("valid", False),
                "reason": localization.get("reason"),
                "tag_count": localization.get("tag_count"),
                "received_image_path": localization.get("received_image_path") or "",
            }
            for label, localization in entries
        ]

        if valid_entries:
            valid_localizations = [localization for _, localization in valid_entries]
            yaw_source = predicted_pose
            if yaw_source is None:
                front_entry = next((loc["pose"] for label, loc in valid_entries if label == "front"), None)
                yaw_source = front_entry or valid_localizations[0]["pose"]
            fused_pose = {
                "x": sum(loc["pose"]["x"] for loc in valid_localizations) / len(valid_localizations),
                "y": sum(loc["pose"]["y"] for loc in valid_localizations) / len(valid_localizations),
                "z": sum(loc["pose"].get("z", 0.0) for loc in valid_localizations) / len(valid_localizations),
                "yaw_deg": float(yaw_source["yaw_deg"]),
                "pitch_deg": float(yaw_source.get("pitch_deg", 0.0)),
                "roll_deg": float(yaw_source.get("roll_deg", 0.0)),
                "frame": yaw_source.get("frame", "world"),
                "valid": True,
            }
            tag_ids = sorted(
                {
                    int(tag_id)
                    for localization in valid_localizations
                    for tag_id in localization.get("tag_ids", [])
                }
            )
            tag_observations = []
            for label, localization in valid_entries:
                for observation in localization.get("tag_observations", []):
                    tag_observations.append(
                        {
                            **observation,
                            "scan_label": label,
                        }
                    )
            reprojection_errors = [
                float(localization.get("reprojection_error", -1.0))
                for localization in valid_localizations
                if localization.get("reprojection_error", -1.0) >= 0
            ]
            base_localization = dict(valid_localizations[0])
            return {
                **base_localization,
                "pose": fused_pose,
                "camera_pose": dict(fused_pose),
                "tag_ids": tag_ids,
                "tag_observations": tag_observations,
                "tag_count": len(tag_ids),
                "point_count": sum(int(localization.get("point_count", 0)) for localization in valid_localizations),
                "reprojection_error": (
                    sum(reprojection_errors) / len(reprojection_errors)
                    if reprojection_errors else -1.0
                ),
                "source": "batch_scan_fused",
                "reason": "ok",
                "observation_valid": True,
                "confidence": "batch_scan_fused",
                "allow_navigation": True,
                "scan_summary": summary,
            }

        template = dict(entries[0][1]) if entries else {}
        if predicted_pose is not None:
            predicted_navigation_pose = {
                **predicted_pose,
                "valid": True,
            }
            return {
                **template,
                "pose": predicted_navigation_pose,
                "camera_pose": dict(predicted_navigation_pose),
                "tag_ids": [],
                "tag_observations": [],
                "tag_count": 0,
                "point_count": 0,
                "reprojection_error": -1.0,
                "source": "batch_scan_predicted",
                "reason": "batch_scan_all_invalid",
                "observation_valid": False,
                "confidence": "predicted_batch_boundary",
                "allow_navigation": True,
                "scan_summary": summary,
            }

        invalid_pose = {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "yaw_deg": 0.0,
            "pitch_deg": 0.0,
            "roll_deg": 0.0,
            "frame": "world",
            "valid": False,
        }
        return {
            **template,
            "pose": invalid_pose,
            "camera_pose": dict(invalid_pose),
            "tag_ids": [],
            "tag_observations": [],
            "tag_count": 0,
            "point_count": 0,
            "reprojection_error": -1.0,
            "source": "batch_scan_invalid",
            "reason": "batch_scan_all_invalid",
            "observation_valid": False,
            "confidence": "invalid",
            "allow_navigation": False,
            "scan_summary": summary,
        }

    def _plan_aggressive_action_batch(
        self,
        session,
        localization: dict,
        batch_size: int,
    ) -> tuple[list[dict], dict]:
        simulated_session = copy.deepcopy(session)
        simulated_session.node_scan_completed_edge_index = simulated_session.route_edge_index
        simulated_pose = dict(localization["pose"])
        simulated_localization = {
            **localization,
            "pose": dict(simulated_pose),
            "camera_pose": dict(simulated_pose),
        }
        actions: list[dict] = []
        stop_reason = "batch_full"

        for _ in range(batch_size):
            replan_info = self._refresh_planned_path(simulated_session, simulated_pose, simulated_session.goal)
            self._advance_route_edge(simulated_session, simulated_pose)
            simulated_session.path_preview = self._current_path_preview(simulated_session)

            distance_to_goal = self._distance_to_goal(simulated_pose, simulated_session.goal)
            if distance_to_goal <= self.goal_reach_tolerance_cm:
                stop_reason = "goal_reached"
                break

            tracking_context = self._edge_tracking_context(
                simulated_session,
                simulated_localization,
                simulated_session.goal,
            )
            if tracking_context.get("scan_required") or simulated_session.execution_mode == "NODE_SCAN":
                stop_reason = "boundary_scan_required"
                break

            planner_failed = not bool(simulated_session.planned_path)
            if planner_failed:
                stop_reason = "planner_failed"
                break

            current_edge = self._current_route_edge(simulated_session)
            entry_heading_tolerance_override = None
            entry_path_deviation_tolerance_override = None
            if (
                simulated_session.execution_mode == "ENTRY_APPROACH"
                and simulated_session.route_edge_index > 0
                and current_edge is not None
                and not self._is_core_route_edge(current_edge[0], current_edge[1])
            ):
                entry_heading_tolerance_override = self.action_policy.reentry_drive_heading_tolerance
                entry_path_deviation_tolerance_override = self.action_policy.reentry_path_deviation_tolerance

            command, debug = self.action_policy.decide(
                simulated_localization,
                simulated_session.goal,
                simulated_session.path_preview,
                planner_failed=planner_failed,
                action_failed=False,
                target_heading_deg=tracking_context["target_heading_deg"],
                target_source_override=tracking_context["target_source"],
                target_point=tracking_context["target_point"],
                execution_mode=simulated_session.execution_mode,
                control_mode=simulated_session.control_mode,
                forward_commit_remaining=simulated_session.forward_commit_remaining,
                distance_to_edge_end_cm=tracking_context["distance_to_edge_end_cm"],
                turn_prepare_active=tracking_context["turn_prepare_active"],
                goal_heading_active=tracking_context["goal_heading_active"],
                path_deviation_cm=tracking_context["path_deviation_cm"],
                turn_enter_threshold=self.turn_enter_threshold,
                turn_exit_threshold=self.turn_exit_threshold,
                drive_heading_tolerance=self.drive_heading_tolerance,
                entry_drive_heading_tolerance=entry_heading_tolerance_override,
                entry_path_deviation_tolerance=entry_path_deviation_tolerance_override,
            )
            if self._is_head_turn_command(command["command"]):
                stop_reason = "head_scan_command_generated"
                break
            if command["command"] in {"stand", "noop"}:
                stop_reason = f"command_{command['command']}"
                break

            actions.append(command)
            simulated_session.last_command = command
            self._update_execution_state(simulated_session, command, debug)
            simulated_session.pose_at_last_command = dict(simulated_pose)
            simulated_pose = self._project_pose_with_command(simulated_pose, command["command"])
            simulated_localization = {
                **simulated_localization,
                "pose": dict(simulated_pose),
                "camera_pose": dict(simulated_pose),
                "observation_valid": False,
                "allow_navigation": True,
                "confidence": "aggressive_open_loop_prediction",
            }
            self._consume_action_result(
                simulated_session,
                {
                    "command_id": command["command_id"],
                    "command": command["command"],
                    "status": "done",
                    "error": "",
                },
                simulated_localization,
            )
            simulated_session.last_pose = dict(simulated_pose)
            if replan_info["replanned"] and stop_reason == "batch_full":
                stop_reason = "batch_full"

        return actions, {
            "stop_reason": stop_reason,
            "predicted_end_pose": {
                "x": round(simulated_pose["x"], 3),
                "y": round(simulated_pose["y"], 3),
                "z": round(simulated_pose.get("z", 0.0), 3),
                "yaw_deg": round(simulated_pose["yaw_deg"], 3),
                "pitch_deg": round(simulated_pose.get("pitch_deg", 0.0), 3),
                "roll_deg": round(simulated_pose.get("roll_deg", 0.0), 3),
                "frame": simulated_pose.get("frame", "world"),
                "valid": simulated_pose.get("valid", True),
            },
            "preview_after_batch": self._current_path_preview(simulated_session),
        }

    def _consume_action_result(self, session, last_action: dict | None, localization: dict) -> bool:
        if not last_action:
            session.last_verification = None
            return False

        status = last_action.get("status")
        if status == "done":
            if not self._is_head_turn_command(last_action.get("command")):
                session.completed_action_count += 1
            if self._is_forward_command(last_action.get("command")):
                session.forward_commit_remaining = max(0, session.forward_commit_remaining - 1)
                if session.execution_mode == "EDGE_COMMIT":
                    session.edge_commit_steps_remaining = max(0, session.edge_commit_steps_remaining - 1)
        if status in {"failed", "timeout", "rejected"}:
            if self._is_head_turn_command(last_action.get("command")):
                self._reset_head_scan(session)
            session.action_fail_count += 1
            session.error = last_action.get("error") or f"action_{status}"
            session.execution_mode = "NODE_TURN"
            session.edge_progress_state = None
            session.edge_commit_edge_index = -1
            session.edge_commit_steps_remaining = 0
            session.edge_commit_total_steps = 0
            session.edge_commit_target_point = None
            session.control_mode = "TURN"
            session.forward_commit_remaining = 0
            session.last_verification = {
                "verified": False,
                "reason": session.error,
                "status": status,
            }
            return True

        verification = self._verify_action_effect(session, last_action, localization)
        session.last_verification = verification
        if verification["verified"] is False:
            session.action_fail_count += 1
            session.error = verification["reason"]
            return True

        if verification["verified"] is True:
            session.action_fail_count = 0
        return False

    def _verify_action_effect(self, session, last_action: dict, localization: dict) -> dict:
        command = last_action.get("command")
        if self._is_head_turn_command(command):
            return {
                "verified": True,
                "reason": "head_turn_unchecked",
                "status": last_action.get("status"),
            }

        current_pose = localization["pose"]
        previous_pose = session.pose_at_last_command
        if previous_pose is None:
            return {"verified": True, "reason": "no_previous_pose", "status": last_action.get("status")}
        if not current_pose["valid"]:
            return {"verified": None, "reason": "current_pose_unverified", "status": last_action.get("status")}

        dx = current_pose["x"] - previous_pose["x"]
        dy = current_pose["y"] - previous_pose["y"]
        distance_delta = math.hypot(dx, dy)
        yaw_delta = abs(self._normalize_angle(current_pose["yaw_deg"] - previous_pose["yaw_deg"]))

        if command in {
            "forward_small",
            "forward_medium",
            "forward_large",
            "forward_fast",
            "backward_small",
            "backward_medium",
        } and distance_delta < 1.0:
            return {
                "verified": False,
                "reason": "forward_motion_too_small",
                "distance_delta": round(distance_delta, 3),
                "yaw_delta": round(yaw_delta, 3),
                "status": last_action.get("status"),
            }
        if command in {
            "turn_left_small",
            "turn_right_small",
            "turn_left_medium",
            "turn_right_medium",
            "turn_left_large",
            "turn_right_large",
            "turn_left_very_large",
            "turn_right_very_large",
            "search_left",
            "search_right",
        } and yaw_delta < 1.0:
            return {
                "verified": False,
                "reason": "turn_delta_too_small",
                "distance_delta": round(distance_delta, 3),
                "yaw_delta": round(yaw_delta, 3),
                "status": last_action.get("status"),
            }

        return {
            "verified": True,
            "reason": "ok",
            "distance_delta": round(distance_delta, 3),
            "yaw_delta": round(yaw_delta, 3),
            "status": last_action.get("status"),
        }

    def _filter_localization(
        self,
        session,
        localization: dict,
        predicted_pose: dict | None,
        last_action: dict | None,
        use_motion_prediction: bool,
    ) -> dict:
        pose = localization["pose"]
        if self._is_side_head_turn_command(last_action.get("command") if last_action else None):
            return self._filter_head_turn_localization(session, localization, predicted_pose)

        if not pose["valid"]:
            if predicted_pose is None:
                return {
                    **localization,
                    "observation_valid": False,
                    "confidence": "invalid",
                    "allow_navigation": False,
                }
            return {
                **localization,
                "pose": {
                    **predicted_pose,
                    "valid": False,
                },
                "reason": localization.get("reason", "observation_invalid"),
                "observation_valid": False,
                "confidence": "predicted",
                "allow_navigation": True,
            }

        if (
            session.goal is not None
            and self._distance_to_goal(pose, self._planned_path_goal(session.goal))
            <= self.action_policy.final_approach_direct_distance + 5.0
        ):
            return {
                **localization,
                "observation_valid": True,
                "confidence": "trusted",
                "allow_navigation": True,
            }

        if (
            use_motion_prediction
            and session.trajectory_consistency_enabled
            and predicted_pose is not None
            and not self._pose_matches_prediction(pose, predicted_pose)
        ):
            return {
                **localization,
                "pose": {
                    **predicted_pose,
                    "valid": False,
                },
                "reason": "pose_inconsistent_with_history",
                "observation_valid": False,
                "confidence": "predicted",
                "allow_navigation": True,
            }

        if (
            use_motion_prediction
            and session.trajectory_consistency_enabled
            and last_action
            and session.pose_at_last_command is not None
            and not self._is_trajectory_consistent(session.pose_at_last_command, pose, last_action)
        ):
            fallback_pose = predicted_pose or session.pose_at_last_command
            return {
                **localization,
                "pose": {
                    **fallback_pose,
                    "valid": False,
                },
                "reason": "trajectory_inconsistent_with_last_action",
                "observation_valid": False,
                "confidence": "predicted" if predicted_pose is not None else "invalid",
                "allow_navigation": predicted_pose is not None,
            }

        if session.last_valid_pose is None:
            return {
                **localization,
                "observation_valid": True,
                "confidence": "trusted",
                "allow_navigation": True,
            }
        jump_distance = math.hypot(
            pose["x"] - session.last_valid_pose["x"],
            pose["y"] - session.last_valid_pose["y"],
        )
        if jump_distance <= self.max_pose_jump:
            return {
                **localization,
                "observation_valid": True,
                "confidence": "trusted",
                "allow_navigation": True,
            }

        return {
            **localization,
            "pose": {
                **(predicted_pose or pose),
                "valid": False,
            },
            "reason": "pose_jump_too_large",
            "observation_valid": False,
            "confidence": "predicted" if predicted_pose is not None else "invalid",
            "allow_navigation": predicted_pose is not None,
        }

    def _predict_pose(self, session, last_action: dict | None) -> dict | None:
        base_pose = session.pose_at_last_command or session.trusted_pose or session.last_valid_pose
        if base_pose is None:
            return None
        if not last_action or last_action.get("status") != "done":
            return dict(base_pose)

        predicted_pose = dict(base_pose)
        command = last_action.get("command")
        if self._is_head_turn_command(command):
            return predicted_pose
        yaw_deg = predicted_pose["yaw_deg"]

        turn_delta = self._COMMAND_TURN_DELTA_DEG.get(command)
        if turn_delta is not None:
            predicted_pose["yaw_deg"] = self._normalize_angle(yaw_deg + turn_delta)
            return predicted_pose

        forward_distance = self._COMMAND_LINEAR_DISTANCE_CM.get(command)
        if forward_distance is not None:
            yaw_rad = math.radians(yaw_deg)
            predicted_pose["x"] = predicted_pose["x"] + forward_distance * math.cos(yaw_rad)
            predicted_pose["y"] = predicted_pose["y"] + forward_distance * math.sin(yaw_rad)
            return predicted_pose

        return predicted_pose

    def _project_pose_with_command(self, pose: dict, command_name: str | None) -> dict:
        projected_pose = dict(pose)
        if command_name is None:
            return projected_pose

        turn_delta = self._COMMAND_TURN_DELTA_DEG.get(command_name)
        if turn_delta is not None:
            projected_pose["yaw_deg"] = self._normalize_angle(projected_pose["yaw_deg"] + turn_delta)

        linear_distance = self._COMMAND_LINEAR_DISTANCE_CM.get(command_name)
        if linear_distance:
            yaw_rad = math.radians(projected_pose["yaw_deg"])
            projected_pose["x"] = projected_pose["x"] + linear_distance * math.cos(yaw_rad)
            projected_pose["y"] = projected_pose["y"] + linear_distance * math.sin(yaw_rad)

        lateral_distance = command_lateral_distance_cm(command_name)
        if lateral_distance:
            lateral_yaw_rad = math.radians(projected_pose["yaw_deg"] + 90.0)
            projected_pose["x"] = projected_pose["x"] + lateral_distance * math.cos(lateral_yaw_rad)
            projected_pose["y"] = projected_pose["y"] + lateral_distance * math.sin(lateral_yaw_rad)
        return projected_pose

    def _should_use_motion_prediction(self, session, last_action: dict | None) -> bool:
        if last_action is None or last_action.get("status") != "done":
            return False
        if self._is_head_turn_command(last_action.get("command")):
            return False
        if session.completed_action_count < self.warmup_action_count:
            return False
        return session.trajectory_consistency_enabled

    def _pose_matches_prediction(self, pose: dict, predicted_pose: dict) -> bool:
        position_error = math.hypot(
            pose["x"] - predicted_pose["x"],
            pose["y"] - predicted_pose["y"],
        )
        yaw_error = abs(self._normalize_angle(pose["yaw_deg"] - predicted_pose["yaw_deg"]))
        return (
            position_error <= self.max_prediction_position_error
            and yaw_error <= self.max_prediction_yaw_error
        )

    def _is_trajectory_consistent(self, previous_pose: dict, current_pose: dict, last_action: dict) -> bool:
        command = last_action.get("command")
        max_distance, max_yaw_delta = self._command_motion_limits(command)
        distance_delta = math.hypot(
            current_pose["x"] - previous_pose["x"],
            current_pose["y"] - previous_pose["y"],
        )
        yaw_delta = abs(self._normalize_angle(current_pose["yaw_deg"] - previous_pose["yaw_deg"]))
        return distance_delta <= max_distance and yaw_delta <= max_yaw_delta

    @staticmethod
    def _command_motion_limits(command: str | None) -> tuple[float, float]:
        if command == "forward_small":
            return 8.0, 50.0
        if command == "forward_medium":
            return 18.0, 50.0
        if command == "forward_large":
            return 35.0, 50.0
        if command == "forward_fast":
            return 40.0, 50.0
        if command == "backward_small":
            return 8.0, 50.0
        if command == "backward_medium":
            return 16.0, 50.0
        if command in {
            "turn_left_small",
            "turn_right_small",
            "turn_left_medium",
            "turn_right_medium",
            "turn_left_large",
            "turn_right_large",
            "turn_left_very_large",
            "turn_right_very_large",
            "search_left",
            "search_right",
            "head_turn_left",
            "head_turn_right",
            "head_turn_front",
        }:
            return 15.0, 90.0
        return 80.0, 180.0

    def _filter_head_turn_localization(
        self,
        session,
        localization: dict,
        reference_pose: dict | None,
    ) -> dict:
        pose = localization["pose"]
        fallback_pose = reference_pose or session.trusted_pose or session.last_valid_pose or session.pose_at_last_command
        if not pose["valid"]:
            if fallback_pose is None:
                return {
                    **localization,
                    "observation_valid": False,
                    "confidence": "invalid",
                    "allow_navigation": False,
                    "yaw_valid": False,
                }
            return {
                **localization,
                "pose": {
                    **fallback_pose,
                    "valid": False,
                },
                "reason": localization.get("reason", "observation_invalid"),
                "observation_valid": False,
                "confidence": "head_scan_reference",
                "allow_navigation": False,
                "yaw_valid": False,
            }

        adjusted_pose = dict(pose)
        adjusted_camera_pose = dict(localization.get("camera_pose", pose))
        if fallback_pose is not None:
            adjusted_pose["yaw_deg"] = fallback_pose["yaw_deg"]
            adjusted_camera_pose["yaw_deg"] = fallback_pose["yaw_deg"]
        if session.last_valid_pose is None:
            return {
                **localization,
                "pose": adjusted_pose,
                "camera_pose": adjusted_camera_pose,
                "observation_valid": True,
                "confidence": "head_scan_xy",
                "allow_navigation": True,
                "yaw_valid": False,
            }

        jump_distance = math.hypot(
            adjusted_pose["x"] - session.last_valid_pose["x"],
            adjusted_pose["y"] - session.last_valid_pose["y"],
        )
        if jump_distance <= self.max_pose_jump:
            return {
                **localization,
                "pose": adjusted_pose,
                "camera_pose": adjusted_camera_pose,
                "observation_valid": True,
                "confidence": "head_scan_xy",
                "allow_navigation": True,
                "yaw_valid": False,
            }

        return {
            **localization,
            "pose": {
                **(fallback_pose or adjusted_pose),
                "valid": False,
            },
            "reason": "pose_jump_too_large",
            "observation_valid": False,
            "confidence": "head_scan_reference" if fallback_pose is not None else "invalid",
            "allow_navigation": False,
            "yaw_valid": False,
        }

    @staticmethod
    def _as_navigation_localization(localization: dict) -> dict:
        pose = localization["pose"]
        return {
            **localization,
            "pose": {
                **pose,
                "valid": True,
            },
        }

    def _apply_decision_delay(self, session, command: dict, debug: dict) -> tuple[dict, dict]:
        if not self.enable_recovery_delay:
            session.pending_decision_command = None
            session.pending_decision_count = 0
            return command, debug
        command_name = command["command"]
        if not self._needs_decision_delay(session, command_name, debug):
            session.pending_decision_command = None
            session.pending_decision_count = 0
            return command, debug

        if session.pending_decision_command == command_name:
            session.pending_decision_command = None
            session.pending_decision_count = 0
            return command, debug

        session.pending_decision_command = command_name
        session.pending_decision_count = 1
        delayed = self.action_policy._command("stand")
        debug["decision_delay_applied"] = True
        debug["delayed_command"] = command_name
        return delayed, debug

    @staticmethod
    def _needs_decision_delay(session, command_name: str, debug: dict) -> bool:
        if command_name in {
            "stand",
            "noop",
            "forward_small",
            "forward_medium",
            "forward_large",
            "forward_fast",
            "backward_small",
            "backward_medium",
            "head_turn_left",
            "head_turn_right",
            "head_turn_front",
        }:
            return False
        if debug.get("tracking_execution_mode") in {"ENTRY_APPROACH", "EDGE_COMMIT", "FINAL_APPROACH"}:
            return False
        if debug.get("predicted_navigation_active"):
            return False
        if session.invalid_localization_count > 0:
            return True
        if debug.get("planner_status") == "planner_failed":
            return True
        if command_name.startswith("search_"):
            return True
        return False

    def _override_corridor_forward_progress(
        self,
        pose: dict | None,
        path_preview: list[dict],
        command: dict,
        debug: dict,
    ) -> tuple[dict, dict]:
        command_name = command["command"]
        if command_name not in {"forward_medium", "forward_large"}:
            return command, debug
        if debug.get("tracking_execution_mode") != "ENTRY_APPROACH":
            return command, debug
        if pose is None or not path_preview:
            return command, debug
        if not self._is_axis_aligned_heading(pose["yaw_deg"]):
            return command, debug

        target = path_preview[0]
        target_heading = math.degrees(math.atan2(target["y"] - pose["y"], target["x"] - pose["x"]))
        heading_error = abs(self._normalize_angle(target_heading - pose["yaw_deg"]))
        if heading_error > 12.0:
            return command, debug

        projected_pose = self._project_linear_move(pose, 25.0)
        if not self.environment.is_segment_collision_free(
            (pose["x"], pose["y"]),
            (projected_pose["x"], projected_pose["y"]),
            robot_radius=20.0,
        ):
            return command, debug

        updated_debug = dict(debug)
        updated_debug["corridor_forward_large"] = True
        updated_debug["corridor_heading_error_deg"] = round(heading_error, 3)
        return self.action_policy._command("forward_large"), updated_debug

    def _guard_forward_motion(
        self,
        pose: dict | None,
        command: dict,
        debug: dict,
    ) -> tuple[dict, dict]:
        command_name = command["command"]
        if pose is None or not self._is_forward_command(command_name):
            return command, debug

        move_distance_cm = self._command_linear_distance(command_name)
        if debug.get("tracking_execution_mode") == "ENTRY_APPROACH":
            move_distance_cm = min(move_distance_cm, 5.0)
        projected_pose = self._project_linear_move(pose, move_distance_cm)
        if self.environment.is_segment_collision_free(
            (pose["x"], pose["y"]),
            (projected_pose["x"], projected_pose["y"]),
            robot_radius=20.0,
        ):
            return command, debug

        if debug.get("tracking_turn_prepare_active") and debug.get("tracking_segment_end") is not None:
            edge_end = debug["tracking_segment_end"]
            remaining_distance = debug.get("tracking_distance_to_edge_end_cm")
            if (
                remaining_distance is not None
                and remaining_distance <= self.lookahead_distance_cm
                and self.environment.is_segment_collision_free(
                    (pose["x"], pose["y"]),
                    (edge_end["x"], edge_end["y"]),
                    robot_radius=20.0,
                )
            ):
                updated_debug = dict(debug)
                updated_debug["forward_guard_near_node_release"] = True
                return self.action_policy._command("forward_medium"), updated_debug

        updated_debug = dict(debug)
        updated_debug["forward_guard_blocked"] = True
        updated_debug["forward_guard_distance_cm"] = round(move_distance_cm, 3)
        if debug.get("tracking_execution_mode") == "FINAL_APPROACH":
            small_step_pose = self._project_linear_move(pose, self._command_linear_distance("forward_small"))
            if self.environment.is_segment_collision_free(
                (pose["x"], pose["y"]),
                (small_step_pose["x"], small_step_pose["y"]),
                robot_radius=20.0,
            ):
                updated_debug["forward_guard_replacement"] = "forward_small"
                updated_debug["forward_guard_small_step_release"] = True
                return self.action_policy._command("forward_small"), updated_debug
            updated_debug["next_control_mode"] = "TURN"
            updated_debug["forward_guard_replacement"] = "stand"
            return self.action_policy._command("stand"), updated_debug
        heading_error = debug.get("heading_error_deg", 0.0) or 0.0
        turn_command = self.action_policy._turn_command(float(heading_error))
        if turn_command is None:
            turn_command = "turn_left_large"
        updated_debug["next_control_mode"] = "TURN"
        updated_debug["forward_guard_replacement"] = turn_command
        return self.action_policy._command(turn_command), updated_debug

    @staticmethod
    def _is_head_turn_command(command_name: str | None) -> bool:
        return command_name in {"head_turn_left", "head_turn_right", "head_turn_front"}

    @staticmethod
    def _is_turn_command(command_name: str | None) -> bool:
        return command_name in {
            "turn_left_small",
            "turn_right_small",
            "turn_left_medium",
            "turn_right_medium",
            "turn_left_large",
            "turn_right_large",
            "turn_left_very_large",
            "turn_right_very_large",
            "search_left",
            "search_right",
        }

    @staticmethod
    def _is_forward_command(command_name: str | None) -> bool:
        return command_name in {
            "forward_small",
            "forward_medium",
            "forward_large",
            "forward_fast",
            "backward_small",
            "backward_medium",
        }

    @staticmethod
    def _is_side_head_turn_command(command_name: str | None) -> bool:
        return command_name in {"head_turn_left", "head_turn_right"}

    @staticmethod
    def _is_axis_aligned_heading(yaw_deg: float) -> bool:
        candidates = (0.0, 90.0, -90.0, 180.0, -180.0)
        return min(abs(NavigationService._normalize_angle(yaw_deg - candidate)) for candidate in candidates) <= 12.0

    def _project_linear_move(self, pose: dict, distance_cm: float) -> dict:
        yaw_rad = math.radians(pose["yaw_deg"])
        return {
            **pose,
            "x": pose["x"] + distance_cm * math.cos(yaw_rad),
            "y": pose["y"] + distance_cm * math.sin(yaw_rad),
        }

    @classmethod
    def _command_linear_distance(cls, command_name: str) -> float:
        return cls._COMMAND_LINEAR_DISTANCE_CM.get(command_name, 0.0)

    def _start_head_scan(
        self,
        session,
        localization: dict,
        predicted_pose: dict | None,
        scan_reason: str = "recovery",
    ) -> tuple[dict, dict]:
        session.head_scan_stage = "left_pending"
        session.head_scan_reference_pose = self._head_scan_reference_pose(session, predicted_pose)
        session.head_scan_left_pose = None
        session.head_scan_right_pose = None
        session.head_scan_fused_pose = None
        session.node_scan_edge_index = session.route_edge_index if scan_reason == "node_scan" else -1
        session.execution_mode = "NODE_SCAN"
        session.edge_progress_state = None
        session.control_mode = "TURN"
        session.forward_commit_remaining = 0
        session.edge_commit_steps_remaining = 0
        return self.action_policy._command("head_turn_left"), {
            "planner_status": "skip_due_to_invalid_localization",
            "recovery": "head_scan_started" if scan_reason == "recovery" else "node_scan_started",
            "head_scan_stage": session.head_scan_stage,
            "scan_reason": scan_reason,
            "invalid_localization_count": session.invalid_localization_count,
            "localization_confidence": localization.get("confidence", "invalid"),
            "observation_valid": localization.get("observation_valid", False),
        }

    def _continue_head_scan(
        self,
        session,
        localization: dict,
        predicted_pose: dict | None,
    ) -> tuple[dict, dict | None, dict | None]:
        stage = session.head_scan_stage
        if stage is None:
            return localization, None, None

        if stage == "left_pending":
            session.head_scan_left_pose = self._extract_head_scan_pose(localization)
            session.head_scan_stage = "right_pending"
            debug = {
                "planner_status": "head_scan_progress",
                "recovery": "head_scan_left_done",
                "head_scan_stage": session.head_scan_stage,
                "head_scan_left_valid": session.head_scan_left_pose is not None,
            }
            return localization, self.action_policy._command("head_turn_right"), debug

        if stage == "right_pending":
            session.head_scan_right_pose = self._extract_head_scan_pose(localization)
            session.head_scan_fused_pose = self._fuse_head_scan_pose(session, predicted_pose)
            session.head_scan_stage = "front_pending"
            debug = {
                "planner_status": "head_scan_progress",
                "recovery": "head_scan_right_done",
                "head_scan_stage": session.head_scan_stage,
                "head_scan_left_valid": session.head_scan_left_pose is not None,
                "head_scan_right_valid": session.head_scan_right_pose is not None,
                "head_scan_fused_available": session.head_scan_fused_pose is not None,
            }
            return localization, self.action_policy._command("head_turn_front"), debug

        if stage == "front_pending":
            session.head_scan_stage = None
            if localization.get("observation_valid", localization["pose"]["valid"]):
                if session.node_scan_edge_index >= 0:
                    session.node_scan_completed_edge_index = session.node_scan_edge_index
                    session.node_scan_edge_index = -1
                self._reset_head_scan(session)
                return localization, None, None

            fused_localization = self._build_head_scan_fused_localization(session, localization)
            if fused_localization is not None and session.node_scan_edge_index >= 0:
                session.node_scan_completed_edge_index = session.node_scan_edge_index
                session.node_scan_edge_index = -1
            self._reset_head_scan(session)
            return fused_localization or localization, None, None

        return localization, None, None

    def _build_head_scan_fused_localization(self, session, localization: dict) -> dict | None:
        fused_pose = session.head_scan_fused_pose or self._fuse_head_scan_pose(session, None)
        if fused_pose is None:
            return None
        return {
            **localization,
            "pose": fused_pose,
            "camera_pose": dict(fused_pose),
            "reason": "head_scan_fused",
            "observation_valid": True,
            "confidence": "head_scan_fused",
            "allow_navigation": True,
            "yaw_valid": True,
        }

    def _fuse_head_scan_pose(self, session, predicted_pose: dict | None) -> dict | None:
        reference_pose = self._head_scan_reference_pose(session, predicted_pose)
        candidates = []
        if reference_pose is not None:
            candidates.append(reference_pose)
        if session.head_scan_left_pose is not None:
            candidates.append(session.head_scan_left_pose)
        if session.head_scan_right_pose is not None:
            candidates.append(session.head_scan_right_pose)
        if len(candidates) < 2:
            return None

        z_values = [pose.get("z", 0.0) for pose in candidates]
        yaw_source = reference_pose or session.head_scan_left_pose or session.head_scan_right_pose
        return {
            "x": sum(pose["x"] for pose in candidates) / len(candidates),
            "y": sum(pose["y"] for pose in candidates) / len(candidates),
            "z": sum(z_values) / len(z_values),
            "yaw_deg": yaw_source["yaw_deg"] if yaw_source is not None else 0.0,
            "pitch_deg": yaw_source.get("pitch_deg", 0.0) if yaw_source is not None else 0.0,
            "roll_deg": yaw_source.get("roll_deg", 0.0) if yaw_source is not None else 0.0,
            "frame": yaw_source.get("frame", "world") if yaw_source is not None else "world",
            "valid": True,
        }

    @staticmethod
    def _extract_head_scan_pose(localization: dict) -> dict | None:
        if not localization.get("observation_valid", localization["pose"]["valid"]):
            return None
        return dict(localization["pose"])

    def _head_scan_reference_pose(self, session, predicted_pose: dict | None) -> dict | None:
        base_pose = predicted_pose or session.head_scan_reference_pose or session.trusted_pose or session.last_valid_pose
        if base_pose is None:
            return None
        return dict(base_pose)

    @staticmethod
    def _reset_head_scan(session) -> None:
        session.head_scan_stage = None
        session.head_scan_reference_pose = None
        session.head_scan_left_pose = None
        session.head_scan_right_pose = None
        session.head_scan_fused_pose = None
        if session.node_scan_edge_index < 0:
            session.node_scan_edge_index = -1

    def _update_execution_state(self, session, command: dict, debug: dict) -> None:
        command_name = command["command"]
        if self._is_turn_command(command_name):
            session.control_mode = "TURN"
            session.forward_commit_remaining = 0
            session.alignment_target_yaw_deg = debug.get("target_heading_deg")
            return
        if self._is_forward_command(command_name):
            session.control_mode = "DRIVE"
            session.forward_commit_remaining = max(
                session.forward_commit_remaining,
                self.forward_commit_steps,
            )
            session.alignment_target_yaw_deg = debug.get("target_heading_deg")
            return
        if command_name == "stand" and debug.get("next_control_mode") == "DRIVE":
            session.control_mode = "DRIVE"
            session.alignment_target_yaw_deg = debug.get("target_heading_deg")
            return
        if command_name == "stand":
            session.forward_commit_remaining = 0

    def _prepare_command_tracking(self, session, pose: dict, command: dict) -> None:
        if pose["valid"]:
            session.pose_at_last_command = dict(pose)
        session.last_command = command

    def _log_tick(
        self,
        robot_id: str,
        session,
        command: dict,
        debug: dict,
        raw_localization: dict,
        filtered_localization: dict,
        image_label: str | None = None,
        image_path: str | None = None,
        received_image_path: str | None = None,
        request_meta: dict | None = None,
    ) -> None:
        verification = session.last_verification
        pose_before_action = session.pose_at_last_command
        pose_after_action = session.last_pose
        self.logger.log(
            "tick",
            {
                "robot_id": robot_id,
                "tick_index": session.tick_index,
                "image_label": image_label,
                "image_path": image_path,
                "received_image_path": received_image_path,
                "request_meta": request_meta or {},
                "state": session.state,
                "goal_id": session.goal_id,
                "goal": session.goal,
                "last_pose": session.last_pose,
                "raw_localization": raw_localization,
                "filtered_localization": filtered_localization,
                "pose_before_action": pose_before_action,
                "pose_after_action": pose_after_action,
                "command": command,
                "debug": debug,
                "error": session.error,
                "last_verification": verification,
                "path_preview": session.path_preview,
                "planned_path": session.planned_path,
                "path_segment_index": session.route_edge_index,
                "route_edge_index": session.route_edge_index,
                "execution_mode": session.execution_mode,
                "edge_progress_state": session.edge_progress_state,
                "edge_heading_deg": session.edge_heading_deg,
                "next_edge_heading_deg": session.next_edge_heading_deg,
                "node_turn_target_heading_deg": session.node_turn_target_heading_deg,
                "distance_to_edge_end_cm": session.distance_to_edge_end_cm,
                "turn_prepare_active": session.turn_prepare_active,
                "edge_commit_edge_index": session.edge_commit_edge_index,
                "edge_commit_steps_remaining": session.edge_commit_steps_remaining,
                "edge_commit_total_steps": session.edge_commit_total_steps,
                "edge_commit_target_point": session.edge_commit_target_point,
                "node_scan_edge_index": session.node_scan_edge_index,
                "node_scan_completed_edge_index": session.node_scan_completed_edge_index,
                "control_mode": session.control_mode,
                "alignment_target_yaw_deg": session.alignment_target_yaw_deg,
                "forward_commit_remaining": session.forward_commit_remaining,
                "predicted_navigation_count": session.predicted_navigation_count,
                "route_graph_locked_node_ids": session.route_graph_locked_node_ids,
                "tag_ids": filtered_localization.get("tag_ids", []),
                "tag_count": filtered_localization.get("tag_count"),
                "point_count": filtered_localization.get("point_count"),
                "reprojection_error": filtered_localization.get("reprojection_error"),
            },
        )

    @staticmethod
    def _distance_to_goal(pose: dict, goal: dict) -> float:
        return math.hypot(goal["x"] - pose["x"], goal["y"] - pose["y"])

    def _preserve_arrival_confirm_count(self, session, reference_pose: dict | None = None) -> int:
        if session.goal is None or session.arrival_confirm_count <= 0:
            return 0
        pose = reference_pose or session.last_valid_pose or session.trusted_pose or session.pose_at_last_command
        if pose is None:
            return 0
        if self._distance_to_goal(pose, session.goal) > self.goal_reach_tolerance_cm + 2.0:
            return 0
        return min(session.arrival_confirm_count, self.arrival_confirm_frames - 1)

    def _goal_heading_satisfied(self, pose: dict, goal: dict) -> bool:
        inward_heading = self.action_policy._inward_heading(pose)
        if inward_heading is not None:
            heading_error = abs(self._normalize_angle(inward_heading - pose["yaw_deg"]))
            return heading_error <= self.action_policy.final_heading_threshold
        desired_yaw_deg = goal.get("desired_yaw_deg")
        if desired_yaw_deg is None:
            return True
        heading_error = abs(self._normalize_angle(desired_yaw_deg - pose["yaw_deg"]))
        return heading_error <= self.action_policy.final_heading_threshold

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        while angle > 180.0:
            angle -= 360.0
        while angle < -180.0:
            angle += 360.0
        return angle

    @staticmethod
    def _response(session, command, debug):
        return {
            "tick_index": session.tick_index,
            "state": session.state,
            "goal_reached": session.goal_reached,
            "localization": session.last_localization,
            "path_preview": session.path_preview,
            "planned_path": session.planned_path,
            "path_segment_index": session.route_edge_index,
            "route_edge_index": session.route_edge_index,
            "execution_mode": session.execution_mode,
            "control_mode": session.control_mode,
            "forward_commit_remaining": session.forward_commit_remaining,
            "edge_commit_steps_remaining": session.edge_commit_steps_remaining,
            "edge_commit_total_steps": session.edge_commit_total_steps,
            "edge_commit_target_point": session.edge_commit_target_point,
            "node_scan_completed_edge_index": session.node_scan_completed_edge_index,
            "predicted_navigation_count": session.predicted_navigation_count,
            "route_graph_locked_node_ids": session.route_graph_locked_node_ids,
            "next_action": command,
            "debug": debug,
        }

    @staticmethod
    def _batch_response(session, command, action_batch: list[dict], debug: dict):
        response = NavigationService._response(session, command, debug)
        response["action_batch"] = action_batch
        response["batch_size"] = len(action_batch)
        return response
