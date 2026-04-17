import os
import time

import cv2

from system_2.robot.config import CAMERA_DEVICE, IMG_ROOT


def capture_image(filename="capture.jpg"):
    os.makedirs(IMG_ROOT, exist_ok=True)
    image_path = os.path.join(IMG_ROOT, filename)
    os.system(f"fswebcam --no-banner --save {image_path} -d {CAMERA_DEVICE} 2> /dev/null")
    time.sleep(0.5)
    return image_path


def capture_image_array(filename="capture.jpg"):
    image_path = capture_image(filename)
    return cv2.imread(image_path)


def capture_image_with_path(filename="capture.jpg"):
    image_path = capture_image(filename)
    return cv2.imread(image_path), image_path


def capture_and_localize_with_host(host_interface, filename="localize.jpg"):
    image = capture_image_array(filename)
    if image is None:
        return None
    return host_interface.localize_image(image)
