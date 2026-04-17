from system_2.global_config import command_robot_name, command_wait_time_sec


class ActionExecutor:
    def __init__(self, dry_run: bool = True):
        self.dry_run = dry_run

    def execute(self, command: dict) -> dict:
        action_name = command["command"]
        mapped = command_robot_name(action_name)
        if mapped is None and action_name != "noop":
            return self._result(command, "rejected", "unsupported command: %s" % action_name)
        if self.dry_run or action_name == "noop":
            return self._result(command, "done", "")

        from system_2.robot.robot_actions import run_action_and_wait

        wait_time = command_wait_time_sec(action_name, default=2.0)
        success = run_action_and_wait(mapped, wait_time=wait_time)
        return self._result(command, "done" if success else "failed", "" if success else "action execution failed")

    @staticmethod
    def _result(command: dict, status: str, error: str) -> dict:
        return {
            "command_id": command["command_id"],
            "command": command["command"],
            "status": status,
            "error": error,
        }
