#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prints what arrives on a frame topic: an example of a Python node that reads RCDL frames
without a copy.

    ros2 run rcdl_ros frame_info.py [--ros-args -r image:=/overlay/image]
"""
import time

import rclpy
from rclpy.node import Node

from rcdl_ros.frames import FrameSubscriber


class FrameInfo(Node):
    def __init__(self):
        super().__init__("frame_info")
        self.count, self.t0 = 0, time.monotonic()
        self.sub = FrameSubscriber(self, "image", self.on_frame)

    def on_frame(self, frame):
        with frame:
            self.count += 1
            if time.monotonic() - self.t0 >= 2.0:
                pixels = frame.numpy()
                rows = pixels[: frame.height]  # (for NV12 these rows are the luma plane)
                self.get_logger().info(
                    f"{frame.width}x{frame.height} {frame.format}, {self.count / (time.monotonic() - self.t0):.1f} "
                    f"frames/s, mean of the first plane {float(rows[:, : frame.width].mean()):.1f}, "
                    f"{self.sub.missed} missed")
                self.count, self.t0 = 0, time.monotonic()


def main():
    rclpy.init()
    node = FrameInfo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
