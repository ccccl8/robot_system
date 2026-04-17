import json
import os
from datetime import datetime

import cv2
import numpy as np


class EventLogger:
    def __init__(self, log_dir: str | None = None):
        base_dir = os.path.dirname(os.path.dirname(__file__))
        self.base_dir = base_dir
        self.log_dir = log_dir or os.path.join(base_dir, "logs")
        self.image_dir = os.path.join(base_dir, "received_images")
        self.super_image_dir = os.path.join(base_dir, "received_images_super")
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.image_dir, exist_ok=True)
        os.makedirs(self.super_image_dir, exist_ok=True)
        self.log_path = os.path.join(self.log_dir, "host_events.jsonl")

    def log(self, event_type: str, payload: dict) -> None:
        entry = {
            "time": datetime.now().isoformat(),
            "event": event_type,
            "payload": payload,
        }
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def save_received_image(
        self,
        image: np.ndarray,
        event_type: str,
        robot_id: str | None = None,
        image_label: str | None = None,
        request_id: str | None = None,
    ) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_robot_id = self._sanitize_part(robot_id or "unknown_robot")
        safe_event_type = self._sanitize_part(event_type)
        safe_request_id = self._sanitize_part(request_id or "no_request_id")
        safe_label = self._sanitize_part(image_label or "frame")

        filename = f"{timestamp}_{safe_event_type}_{safe_robot_id}_{safe_request_id}_{safe_label}.jpg"
        abs_path = os.path.join(self.image_dir, filename)
        if not cv2.imwrite(abs_path, image):
            raise ValueError("image save failed")
        return abs_path

    def build_super_image_path(self, received_image_path: str) -> str:
        return os.path.join(self.super_image_dir, os.path.basename(received_image_path))

    @staticmethod
    def _sanitize_part(value: str) -> str:
        sanitized = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(value).strip())
        return sanitized[:80] or "unknown"
