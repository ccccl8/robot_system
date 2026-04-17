import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2

if __package__ is None or __package__ == "":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(script_dir))
    if script_dir in sys.path:
        sys.path.remove(script_dir)
    sys.path.insert(0, parent_dir)

from system_2.host.localization import AprilTagLocalizationService
from system_2.host.navigation import NavigationService


class NullLogger:
    def log(self, event_type: str, payload: dict) -> None:
        return


@dataclass(frozen=True)
class SessionRecord:
    session_id: str
    robot_id: str
    goal_id: str | None
    goal: dict | None
    start_time: str
    end_time: str
    tick_count: int
    invalid_tick_count: int
    source: str
    events: list[dict]


def load_events(log_path: Path) -> list[dict]:
    events = []
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def extract_sessions(events: list[dict]) -> list[SessionRecord]:
    sessions: list[SessionRecord] = []
    active: dict[str, dict] = {}
    session_counter = 0

    for entry in events:
        event_type = entry.get("event")
        payload = entry.get("payload", {})
        event_time = entry.get("time")

        if event_type == "goal_set":
            robot_id = payload.get("robot_id", "unknown_robot")
            existing = active.pop(robot_id, None)
            if existing and existing["events"]:
                sessions.append(_build_session(existing))
            session_counter += 1
            active[robot_id] = {
                "session_id": f"session-{session_counter:03d}",
                "robot_id": robot_id,
                "goal_id": payload.get("goal_id"),
                "goal": payload.get("goal"),
                "start_time": event_time,
                "end_time": event_time,
                "events": [],
                "source": "goal_set",
            }
            continue

        if event_type != "tick":
            continue

        robot_id = payload.get("robot_id", "unknown_robot")
        current = active.get(robot_id)
        if current is None:
            session_counter += 1
            current = {
                "session_id": f"session-{session_counter:03d}",
                "robot_id": robot_id,
                "goal_id": payload.get("goal_id"),
                "goal": payload.get("goal"),
                "start_time": event_time,
                "end_time": event_time,
                "events": [],
                "source": "implicit_tick",
            }
            active[robot_id] = current

        current["events"].append(entry)
        current["end_time"] = event_time

    for current in active.values():
        if current["events"]:
            sessions.append(_build_session(current))

    sessions.sort(key=lambda item: item.start_time)
    return sessions


def _build_session(raw: dict) -> SessionRecord:
    invalid_ticks = 0
    for entry in raw["events"]:
        payload = entry.get("payload", {})
        localization = payload.get("filtered_localization") or payload.get("raw_localization") or {}
        pose = localization.get("pose", {})
        if not pose.get("valid", False):
            invalid_ticks += 1

    return SessionRecord(
        session_id=raw["session_id"],
        robot_id=raw["robot_id"],
        goal_id=raw.get("goal_id"),
        goal=raw.get("goal"),
        start_time=raw["start_time"],
        end_time=raw["end_time"],
        tick_count=len(raw["events"]),
        invalid_tick_count=invalid_ticks,
        source=raw["source"],
        events=raw["events"],
    )


def print_session_list(sessions: list[SessionRecord]) -> None:
    for idx, session in enumerate(sessions, start=1):
        goal = session.goal or {}
        print(
            f"[{idx}] {session.session_id} "
            f"time={session.start_time} robot={session.robot_id} "
            f"goal=({goal.get('x')}, {goal.get('y')}) "
            f"ticks={session.tick_count} invalid={session.invalid_tick_count} "
            f"source={session.source}"
        )


def select_session(sessions: list[SessionRecord], selector: str) -> SessionRecord:
    if selector == "latest":
        return sessions[-1]

    for session in sessions:
        if session.session_id == selector:
            return session

    try:
        index = int(selector)
    except ValueError as exc:
        raise ValueError(f"invalid session selector: {selector}") from exc

    if not (1 <= index <= len(sessions)):
        raise ValueError(f"session index out of range: {index}")
    return sessions[index - 1]


def replay_session(
    session: SessionRecord,
    localization_source: str,
    obstacle_only: bool,
) -> dict:
    localization_service = AprilTagLocalizationService()
    navigation_service = NavigationService(logger=NullLogger())
    navigation_service.set_goal(
        session.robot_id,
        {
            "goal_id": session.goal_id or "replay-goal",
            "target": session.goal or {"x": 0.0, "y": 0.0},
        },
    )

    previous_action = None
    replay_rows = []
    command_mismatch_count = 0
    invalid_count = 0

    for step_index, entry in enumerate(session.events, start=1):
        payload = entry["payload"]
        localization = build_localization(
            payload=payload,
            localization_service=localization_service,
            source=localization_source,
            obstacle_only=obstacle_only,
        )
        result = navigation_service.tick(
            robot_id=session.robot_id,
            localization=localization,
            last_action=previous_action,
            image_label=payload.get("image_label"),
            image_path=payload.get("image_path"),
            received_image_path=payload.get("received_image_path"),
            request_meta=payload.get("request_meta"),
        )
        command = result["next_action"]["command"]
        logged_command = payload.get("command", {}).get("command")
        command_matches = command == logged_command
        if not command_matches:
            command_mismatch_count += 1

        if not localization["pose"]["valid"]:
            invalid_count += 1

        replay_rows.append(
            {
                "step": step_index,
                "time": entry.get("time"),
                "image_label": payload.get("image_label"),
                "localization_valid": localization["pose"]["valid"],
                "localization_reason": localization.get("reason"),
                "replay_command": command,
                "logged_command": logged_command,
                "command_matches": command_matches,
                "replay_debug": result.get("debug", {}),
            }
        )
        previous_action = {
            "command_id": result["next_action"]["command_id"],
            "command": command,
            "status": "done",
            "error": "",
        }

    return {
        "session": session,
        "rows": replay_rows,
        "command_mismatch_count": command_mismatch_count,
        "invalid_count": invalid_count,
        "localization_source": localization_source,
        "obstacle_only": obstacle_only,
    }


def build_localization(
    payload: dict,
    localization_service: AprilTagLocalizationService,
    source: str,
    obstacle_only: bool,
) -> dict:
    if source == "logged":
        return payload["raw_localization"]

    image_path = payload.get("received_image_path")
    if not image_path:
        raise FileNotFoundError("tick payload missing received_image_path")
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"failed to read image: {image_path}")
    return localization_service.localize_image(image, obstacle_only=obstacle_only).to_dict()


def print_replay_summary(report: dict, show_steps: bool, show_all_steps: bool) -> None:
    session: SessionRecord = report["session"]
    goal = session.goal or {}
    print(
        f"Replay session={session.session_id} "
        f"time={session.start_time} robot={session.robot_id} "
        f"goal=({goal.get('x')}, {goal.get('y')}) "
        f"ticks={session.tick_count}"
    )
    print(
        f"invalid_localizations={report['invalid_count']} "
        f"command_mismatches={report['command_mismatch_count']}"
    )

    if not show_steps:
        return

    for row in report["rows"]:
        if not show_all_steps and row["command_matches"]:
            continue
        debug = row["replay_debug"]
        print(
            f"step={row['step']:02d} "
            f"valid={row['localization_valid']} "
            f"reason={row['localization_reason']} "
            f"replay={row['replay_command']} "
            f"logged={row['logged_command']} "
            f"match={row['command_matches']} "
            f"recovery={debug.get('recovery_command')} "
            f"invalid_count={debug.get('invalid_localization_count')} "
            f"heading={debug.get('heading_error_deg')}"
        )


def build_report_payload(report: dict) -> dict:
    session: SessionRecord = report["session"]
    goal = session.goal or {}
    rows = []
    for row in report["rows"]:
        debug = row["replay_debug"]
        rows.append(
            {
                "step": row["step"],
                "time": row["time"],
                "image_label": row["image_label"],
                "localization_valid": row["localization_valid"],
                "localization_reason": row["localization_reason"],
                "replay_command": row["replay_command"],
                "logged_command": row["logged_command"],
                "command_matches": row["command_matches"],
                "recovery_command": debug.get("recovery_command"),
                "invalid_localization_count": debug.get("invalid_localization_count"),
                "heading_error_deg": debug.get("heading_error_deg"),
                "distance_to_goal": debug.get("distance_to_goal"),
                "planner_status": debug.get("planner_status"),
            }
        )

    return {
        "session": {
            "session_id": session.session_id,
            "robot_id": session.robot_id,
            "goal_id": session.goal_id,
            "goal": goal,
            "start_time": session.start_time,
            "end_time": session.end_time,
            "tick_count": session.tick_count,
            "invalid_tick_count": session.invalid_tick_count,
            "source": session.source,
        },
        "replay": {
            "localization_source": report["localization_source"],
            "obstacle_only": report["obstacle_only"],
            "command_mismatch_count": report["command_mismatch_count"],
            "invalid_localizations": report["invalid_count"],
        },
        "steps": rows,
    }


def write_json_report(report: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_report_payload(report)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_csv_report(report: dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_report_payload(report)
    session = payload["session"]
    replay = payload["replay"]
    fieldnames = [
        "session_id",
        "robot_id",
        "goal_id",
        "goal_x",
        "goal_y",
        "start_time",
        "end_time",
        "tick_count",
        "session_invalid_tick_count",
        "session_source",
        "replay_localization_source",
        "replay_obstacle_only",
        "replay_command_mismatch_count",
        "replay_invalid_localizations",
        "step",
        "time",
        "image_label",
        "localization_valid",
        "localization_reason",
        "replay_command",
        "logged_command",
        "command_matches",
        "recovery_command",
        "invalid_localization_count",
        "heading_error_deg",
        "distance_to_goal",
        "planner_status",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in payload["steps"]:
            writer.writerow(
                {
                    "session_id": session["session_id"],
                    "robot_id": session["robot_id"],
                    "goal_id": session["goal_id"],
                    "goal_x": session["goal"].get("x"),
                    "goal_y": session["goal"].get("y"),
                    "start_time": session["start_time"],
                    "end_time": session["end_time"],
                    "tick_count": session["tick_count"],
                    "session_invalid_tick_count": session["invalid_tick_count"],
                    "session_source": session["source"],
                    "replay_localization_source": replay["localization_source"],
                    "replay_obstacle_only": replay["obstacle_only"],
                    "replay_command_mismatch_count": replay["command_mismatch_count"],
                    "replay_invalid_localizations": replay["invalid_localizations"],
                    **row,
                }
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay host navigation sessions from mixed logs/images")
    parser.add_argument(
        "--log-path",
        default=str(Path("system") / "logs" / "host_events.jsonl"),
        help="path to host_events.jsonl",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="list extracted sessions and exit",
    )
    parser.add_argument(
        "--session",
        default="latest",
        help="session id, 1-based index, or latest",
    )
    parser.add_argument(
        "--source",
        choices=("logged", "images"),
        default="logged",
        help="use logged localization or re-run localization from received images",
    )
    parser.add_argument(
        "--obstacle-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="used only when --source=images",
    )
    parser.add_argument(
        "--show-steps",
        action="store_true",
        help="print per-step replay results",
    )
    parser.add_argument(
        "--show-all-steps",
        action="store_true",
        help="when used with --show-steps, print matched steps too",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="write replay report to a json file",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="write replay report to a csv file",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    log_path = Path(args.log_path)
    events = load_events(log_path)
    sessions = extract_sessions(events)
    if not sessions:
        print("No replayable sessions found.")
        return 1

    if args.list_sessions:
        print_session_list(sessions)
        return 0

    session = select_session(sessions, args.session)
    report = replay_session(
        session=session,
        localization_source=args.source,
        obstacle_only=args.obstacle_only,
    )
    if args.output_json:
        write_json_report(report, Path(args.output_json))
        print(f"JSON report written to {args.output_json}")
    if args.output_csv:
        write_csv_report(report, Path(args.output_csv))
        print(f"CSV report written to {args.output_csv}")
    print_replay_summary(
        report,
        show_steps=args.show_steps,
        show_all_steps=args.show_all_steps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
