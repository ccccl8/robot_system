import base64

import cv2
import requests

from system_2.robot.config import HOST_IP, HOST_PORT


class HostInterface:
    def __init__(self, host_ip=None, host_port=None):
        self.host_ip = host_ip or HOST_IP
        self.host_port = host_port or HOST_PORT
        self.base_url = f"http://{self.host_ip}:{self.host_port}"
        self.session = requests.Session()

    def check_connection(self) -> bool:
        try:
            response = self.session.get(f"{self.base_url}/status", timeout=2)
            return response.status_code == 200
        except Exception:
            return False

    def localize_image(self, image):
        try:
            image_base64 = self._encode_image(image)
            response = self.session.post(
                f"{self.base_url}/localize",
                json={"image": image_base64},
                timeout=15,
            )
            if response.status_code != 200:
                return None
            payload = response.json()
            return payload.get("data", {}).get("localization")
        except Exception:
            return None

    def set_goal(self, robot_id, goal):
        try:
            response = self.session.post(
                f"{self.base_url}/task/set_goal",
                json={"robot_id": robot_id, "goal": goal},
                timeout=10,
            )
            if response.status_code != 200:
                return None
            return response.json().get("data")
        except Exception:
            return None

    def tick(
        self,
        robot_id,
        image,
        last_action=None,
        image_label=None,
        image_path=None,
    ):
        try:
            image_base64 = self._encode_image(image)
            response = self.session.post(
                f"{self.base_url}/tick",
                json={
                    "robot_id": robot_id,
                    "image": image_base64,
                    "last_action": last_action,
                    "image_label": image_label,
                    "image_path": image_path,
                },
                timeout=20,
            )
            if response.status_code != 200:
                return None
            return response.json().get("data")
        except Exception:
            return None

    def batch_tick(
        self,
        robot_id,
        scan_images,
        last_actions=None,
        image_label=None,
        image_paths=None,
        max_batch_size=None,
    ):
        try:
            encoded_images = {
                str(scan_label): self._encode_image(image)
                for scan_label, image in scan_images.items()
            }
            response = self.session.post(
                f"{self.base_url}/batch_tick",
                json={
                    "robot_id": robot_id,
                    "scan_images": encoded_images,
                    "last_actions": last_actions or [],
                    "image_label": image_label,
                    "image_paths": image_paths or {},
                    "max_batch_size": max_batch_size,
                },
                timeout=30,
            )
            if response.status_code != 200:
                return None
            return response.json().get("data")
        except Exception:
            return None

    @staticmethod
    def _encode_image(image):
        ok, encoded = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("image encode failed")
        return base64.b64encode(encoded).decode("utf-8")
