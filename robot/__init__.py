"""Robot-side helpers for system_2."""

try:
    from .robot_actions import RobotActions, init_robot, run_action, run_action_and_wait, wait_req
except ModuleNotFoundError:  # pragma: no cover
    RobotActions = None
    run_action = None
    run_action_and_wait = None
    init_robot = None
    wait_req = None

__all__ = [
    "RobotActions",
    "run_action",
    "run_action_and_wait",
    "init_robot",
    "wait_req",
]
