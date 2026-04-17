import argparse
from datetime import datetime

from flask import Flask, jsonify, request

from system_2.host.event_logger import EventLogger
from system_2.host.goal_resolver import resolve_goal_request
from system_2.host.localization import AprilTagLocalizationService, decode_base64_image
from system_2.host.navigation import NavigationService


def create_app(
    obstacle_only: bool = True,
    enable_fast_forward: bool = False,
    enable_recovery_delay: bool = False,
) -> Flask:
    app = Flask(__name__)
    logger = EventLogger()
    localization_service = AprilTagLocalizationService()
    navigation_service = NavigationService(
        logger=logger,
        enable_fast_forward=enable_fast_forward,
        enable_recovery_delay=enable_recovery_delay,
    )

    @app.get("/status")
    def status():
        return jsonify(
            {
                "success": True,
                "code": "OK",
                "message": "server running",
                "data": {
                    "service": "system-host",
                    "time": datetime.now().isoformat(),
                    "obstacle_only": obstacle_only,
                    "enable_fast_forward": enable_fast_forward,
                    "enable_recovery_delay": enable_recovery_delay,
                },
            }
        )

    @app.post("/localize")
    def localize():
        payload = request.get_json(silent=True)

        if not payload:
            return _error("INVALID_JSON", "json body required", 400)
        image_base64 = payload.get("image")
        if not image_base64:
            return _error("MISSING_FIELD", "image is required", 400)
        try:
            image = decode_base64_image(image_base64)
            received_image_path = logger.save_received_image(
                image,
                event_type="localize",
                robot_id=payload.get("robot_id"),
                image_label=payload.get("image_label"),
                request_id=payload.get("request_id"),
            )
            result = localization_service.localize_image(
                image,
                obstacle_only=obstacle_only,
                super_image_path=logger.build_super_image_path(received_image_path),
            )
        except ValueError as exc:
            return _error("INVALID_IMAGE", str(exc), 400)
        except Exception as exc:  # pragma: no cover
            return _error("INTERNAL_ERROR", str(exc), 500)

        logger.log(
            "localize",
            {
                "tag_count": result.tag_count,
                "point_count": result.point_count,
                "reason": result.reason,
                "valid": result.pose.valid,
                "obstacle_only": obstacle_only,
                "received_image_path": received_image_path,
                "result": result.to_dict() if result.pose.valid else None,
            },
        )
        return jsonify(
            {
                "success": True,
                "code": "OK",
                "message": "localized",
                "data": {
                    "server_time": datetime.now().isoformat(),
                    "obstacle_only": obstacle_only,
                    "received_image_path": received_image_path,
                    "localization": result.to_dict(),
                },
            }
        )

    @app.post("/task/set_goal")
    def set_goal():
        payload = request.get_json(silent=True)
        if not payload:
            return _error("INVALID_JSON", "json body required", 400)
        robot_id = payload.get("robot_id")
        goal = payload.get("goal")
        if not robot_id or not goal:
            return _error("MISSING_FIELD", "robot_id and goal are required", 400)
        try:
            resolved_goal = resolve_goal_request(goal, navigation_service.environment)
            result = navigation_service.set_goal(robot_id, resolved_goal)
        except KeyError as exc:
            return _error("BAD_REQUEST", f"missing goal field: {exc}", 400)
        return jsonify(
            {
                "success": True,
                "code": "OK",
                "message": "goal set",
                "data": {
                    **result,
                    "resolved_goal": resolved_goal,
                },
            }
        )

    @app.get("/task/status")
    def task_status():
        robot_id = request.args.get("robot_id")
        if not robot_id:
            return _error("MISSING_FIELD", "robot_id is required", 400)
        return jsonify(
            {
                "success": True,
                "code": "OK",
                "message": "task status",
                "data": navigation_service.get_status(robot_id),
            }
        )

    @app.post("/tick")
    def tick():
        payload = request.get_json(silent=True)
        if not payload:
            return _error("INVALID_JSON", "json body required", 400)
        robot_id = payload.get("robot_id")
        image_base64 = payload.get("image")
        if not robot_id or not image_base64:
            return _error("MISSING_FIELD", "robot_id and image are required", 400)
        try:
            image = decode_base64_image(image_base64)
            received_image_path = logger.save_received_image(
                image,
                event_type="tick",
                robot_id=robot_id,
                image_label=payload.get("image_label"),
                request_id=payload.get("request_id"),
            )
            localization = localization_service.localize_image(
                image,
                obstacle_only=obstacle_only,
                super_image_path=logger.build_super_image_path(received_image_path),
            ).to_dict()
        except ValueError as exc:
            return _error("INVALID_IMAGE", str(exc), 400)
        except Exception as exc:  # pragma: no cover
            return _error("INTERNAL_ERROR", str(exc), 500)

        result = navigation_service.tick(
            robot_id=robot_id,
            localization=localization,
            last_action=payload.get("last_action"),
            image_label=payload.get("image_label"),
            image_path=payload.get("image_path"),
            received_image_path=received_image_path,
            request_meta={
                "request_id": payload.get("request_id"),
                "timestamp": payload.get("timestamp"),
            },
        )
        return jsonify(
            {
                "success": True,
                "code": "OK",
                "message": "tick processed",
                "data": {
                    "server_time": datetime.now().isoformat(),
                    "obstacle_only": obstacle_only,
                    "received_image_path": received_image_path,
                    **result,
                },
            }
        )

    @app.post("/batch_tick")
    def batch_tick():
        payload = request.get_json(silent=True)
        if not payload:
            return _error("INVALID_JSON", "json body required", 400)
        robot_id = payload.get("robot_id")
        scan_images = payload.get("scan_images")
        if not robot_id or not isinstance(scan_images, dict) or not scan_images:
            return _error("MISSING_FIELD", "robot_id and scan_images are required", 400)

        scan_localizations = []
        received_image_paths = {}
        try:
            for scan_label, image_base64 in scan_images.items():
                image = decode_base64_image(image_base64)
                image_label = payload.get("image_label")
                scan_image_label = (
                    f"{image_label}_{scan_label}" if image_label else f"batch_scan_{scan_label}"
                )
                received_image_path = logger.save_received_image(
                    image,
                    event_type="batch_tick",
                    robot_id=robot_id,
                    image_label=scan_image_label,
                    request_id=payload.get("request_id"),
                )
                localization = localization_service.localize_image(
                    image,
                    obstacle_only=obstacle_only,
                    super_image_path=logger.build_super_image_path(received_image_path),
                ).to_dict()
                localization["received_image_path"] = received_image_path
                received_image_paths[str(scan_label)] = received_image_path
                scan_localizations.append(
                    {
                        "scan_label": str(scan_label),
                        "received_image_path": received_image_path,
                        "localization": localization,
                    }
                )
        except ValueError as exc:
            return _error("INVALID_IMAGE", str(exc), 400)
        except Exception as exc:  # pragma: no cover
            return _error("INTERNAL_ERROR", str(exc), 500)

        result = navigation_service.tick_open_loop_batch(
            robot_id=robot_id,
            scan_localizations=scan_localizations,
            last_actions=payload.get("last_actions"),
            max_batch_size=payload.get("max_batch_size"),
            image_label=payload.get("image_label"),
            request_meta={
                "request_id": payload.get("request_id"),
                "timestamp": payload.get("timestamp"),
                "mode": "batch_tick",
            },
        )
        return jsonify(
            {
                "success": True,
                "code": "OK",
                "message": "batch tick processed",
                "data": {
                    "server_time": datetime.now().isoformat(),
                    "obstacle_only": obstacle_only,
                    "received_image_paths": received_image_paths,
                    **result,
                },
            }
        )

    return app


def _error(code: str, message: str, status_code: int):
    return (
        jsonify(
            {
                "success": False,
                "code": code,
                "message": message,
                "data": {},
            }
        ),
        status_code,
    )


def main():
    parser = argparse.ArgumentParser(description="system host control service")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--obstacle-only",
        type=lambda value: str(value).lower() in {"1", "true", "yes", "y"},
        default=True,
        help="true: try obstacle tags 1-36 first, then fall back to all tags; false: use all tags directly",
    )
    parser.add_argument(
        "--enable-fast-forward",
        action="store_true",
        help="enable fastForward actions in host action policy",
    )
    parser.add_argument(
        "--enable-recovery-delay",
        action="store_true",
        help="enable recovery-stage decision delay",
    )
    args = parser.parse_args()

    app = create_app(
        obstacle_only=args.obstacle_only,
        enable_fast_forward=args.enable_fast_forward,
        enable_recovery_delay=args.enable_recovery_delay,
    )
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
