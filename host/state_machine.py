from dataclasses import asdict, dataclass, field


class HostState:
    IDLE = "IDLE"
    WAIT_FRAME = "WAIT_FRAME"
    LOCALIZING = "LOCALIZING"
    PLANNING = "PLANNING"
    DECIDING = "DECIDING"
    WAIT_ACTION_DONE = "WAIT_ACTION_DONE"
    VERIFYING = "VERIFYING"
    ARRIVED = "ARRIVED"
    ERROR = "ERROR"


@dataclass
class RobotSession:
    robot_id: str
    state: str = HostState.IDLE
    goal_id: str | None = None
    goal: dict | None = None
    last_pose: dict | None = None
    last_localization: dict | None = None
    last_command: dict | None = None
    last_action_result: dict | None = None
    path_preview: list[dict] = field(default_factory=list)
    goal_reached: bool = False
    error: str | None = None
    valid_localization_count: int = 0
    invalid_localization_count: int = 0
    predicted_navigation_count: int = 0
    arrival_confirm_count: int = 0
    last_distance_to_goal: float | None = None
    last_valid_pose: dict | None = None
    planner_fail_count: int = 0
    action_fail_count: int = 0
    recovery_count: int = 0
    pose_at_last_command: dict | None = None
    last_verification: dict | None = None
    trusted_pose: dict | None = None
    predicted_pose: dict | None = None
    completed_action_count: int = 0
    consistency_anchor_count: int = 0
    trajectory_consistency_enabled: bool = False
    pending_decision_command: str | None = None
    pending_decision_count: int = 0
    head_scan_stage: str | None = None
    head_scan_reference_pose: dict | None = None
    head_scan_left_pose: dict | None = None
    head_scan_right_pose: dict | None = None
    head_scan_fused_pose: dict | None = None
    planned_path: list[dict] = field(default_factory=list)
    path_segment_index: int = 0
    route_edge_index: int = 0
    execution_mode: str = "ENTRY_APPROACH"
    edge_progress_state: str | None = None
    edge_heading_deg: float | None = None
    next_edge_heading_deg: float | None = None
    node_turn_target_heading_deg: float | None = None
    distance_to_edge_end_cm: float | None = None
    turn_prepare_active: bool = False
    turn_prepare_distance_cm: float = 15.0
    edge_commit_edge_index: int = -1
    edge_commit_steps_remaining: int = 0
    edge_commit_total_steps: int = 0
    edge_commit_target_point: dict | None = None
    node_scan_edge_index: int = -1
    node_scan_completed_edge_index: int = -1
    control_mode: str = "TURN"
    alignment_target_yaw_deg: float | None = None
    forward_commit_remaining: int = 0
    last_replan_tick: int = -999999
    route_graph_locked_node_ids: list[int] = field(default_factory=list)
    tick_index: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, RobotSession] = {}

    def get(self, robot_id: str) -> RobotSession:
        if robot_id not in self._sessions:
            self._sessions[robot_id] = RobotSession(robot_id=robot_id)
        return self._sessions[robot_id]
