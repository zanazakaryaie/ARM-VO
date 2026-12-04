#!/usr/bin/env python3
import math
import time
from pathlib import Path

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image


class KittiImagePublisher(Node):
    def __init__(self):
        super().__init__("kitti_image_publisher")
        self.publisher = self.create_publisher(Image, "camera/image_raw", 10)
        self.bridge = CvBridge()

    def play(self):
        folder = self.declare_parameter("sequence", "").value
        speed = self.declare_parameter("playback_speed", 1.0).value
        if not folder:
            raise ValueError("Set sequence to a KITTI sequence folder.")
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("playback_speed must be positive.")

        sequence = Path(folder).expanduser()
        images = sorted((sequence / "image_2").glob("*.png"))
        if not images:
            raise ValueError(f"No PNG images in {sequence / 'image_2'}")
        timestamps = [float(line) for line in (sequence / "times.txt").read_text().splitlines()]
        if len(images) != len(timestamps):
            raise ValueError("Expected one timestamp per image in times.txt.")
        if any(not math.isfinite(t) or t < 0 for t in timestamps):
            raise ValueError("KITTI timestamps must be finite and non-negative.")
        if any(b <= a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("KITTI timestamps must be in increasing order.")

        self.get_logger().info(f"Waiting for a subscriber on {self.publisher.topic_name}")
        while rclpy.ok() and self.publisher.get_subscription_count() == 0:
            rclpy.spin_once(self, timeout_sec=0.1)

        start = time.monotonic()
        for path, stamp in zip(images, timestamps):
            if not rclpy.ok():
                return
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            message = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
            message.header.frame_id = "camera_optical_frame"
            message.header.stamp = Time(nanoseconds=round(stamp * 1e9)).to_msg()
            deadline = start + (stamp - timestamps[0]) / speed
            time.sleep(max(0.0, deadline - time.monotonic()))
            self.publisher.publish(message)
        if not self.publisher.wait_for_all_acked(Duration(seconds=5)):
            self.get_logger().warning("Timed out waiting for image delivery.")
        self.get_logger().info(f"Published {len(images)} images.")


def main():
    rclpy.init()
    node = KittiImagePublisher()
    try:
        node.play()
    except (OSError, ValueError) as error:
        node.get_logger().error(str(error))
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
