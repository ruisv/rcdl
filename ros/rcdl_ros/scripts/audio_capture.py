#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""rcdl_ros audio_capture: a microphone, or a recording, as rcdl_msgs/Audio on `audio`
(16 kHz mono, a message every 100 ms, the way a microphone delivers it).

Parameters:
  device (string, "default")  the ALSA capture device (`arecord -L` lists them); read through
                              `arecord` (alsa-utils)
  file (string, "")           a 16 kHz mono 16-bit .wav to play out instead, in real time
  loop (bool, false)          (file) start over at its end
  exit_at_end (bool, false)   (file) shut down after its end
  subscribers (int, 1)        (file) wait for this many subscribers before it starts
  block (double, 0.1)         seconds of sound a message
"""
import subprocess
import threading
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from rcdl_msgs.msg import Audio
from rcdl_ros import audio


class AudioCapture(Node):
    def __init__(self):
        super().__init__("audio_capture")
        self.device = self.declare_parameter("device", "default").value
        self.file = self.declare_parameter("file", "").value
        self.loop = self.declare_parameter("loop", False).value
        self.exit_at_end = self.declare_parameter("exit_at_end", False).value
        self.subscribers = self.declare_parameter("subscribers", 1).value
        self.block = int(round(self.declare_parameter("block", 0.1).value * audio.RATE))
        self.pub = self.create_publisher(Audio, "audio", QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        self.proc = None
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            self.play_file() if self.file else self.record()
        except Exception as e:  # (the node stays up and says why there is no sound)
            self.get_logger().error(str(e))

    def send(self, pcm, captured):
        self.pub.publish(audio.to_msg(pcm, captured.to_msg()))

    def play_file(self):
        pcm = audio.read_wav(self.file)
        self.get_logger().info(f"{self.file}: {len(pcm) / audio.RATE:.1f} s")
        # What goes out before a subscriber is there is lost to it: the speech nodes take a few
        # seconds to load their models.
        while rclpy.ok() and self.pub.get_subscription_count() < self.subscribers:
            time.sleep(0.1)
        time.sleep(0.5)
        while rclpy.ok():
            t0 = time.monotonic()
            for i in range(0, len(pcm), self.block):
                due = t0 + (i + self.block) / audio.RATE
                time.sleep(max(0.0, due - time.monotonic()))  # (a block goes out once it has been "heard")
                if not rclpy.ok():
                    return
                self.send(pcm[i:i + self.block], self.get_clock().now())
            if not self.loop:
                break
        if self.exit_at_end:
            time.sleep(0.5)
            rclpy.try_shutdown()

    def record(self):
        cmd = ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(audio.RATE), "-c", "1", "-t", "raw"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.get_logger().info(f"recording from {self.device}")
        size = self.block * 2
        while rclpy.ok():
            data = self.proc.stdout.read(size)
            if not data:
                raise RuntimeError("arecord stopped: " + self.proc.stderr.read().decode(errors="replace").strip())
            now = self.get_clock().now()
            pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            # (the block's first sample was captured a block's time ago)
            self.send(pcm, now - Duration(seconds=len(pcm) / audio.RATE))

    def destroy_node(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        super().destroy_node()


def main():
    rclpy.init()
    node = AudioCapture()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
