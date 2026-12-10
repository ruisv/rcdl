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
  wait_for (string, "")       (file) and for these nodes (comma-separated names) to be active: those
                              further down that take a while to load (the chat node's model)
  block (double, 0.1)         seconds of sound a message
  autostart (bool, true)      false: wait for a lifecycle manager (activate starts the sound, deactivate stops it)
"""
import subprocess
import threading
import time

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy

from lifecycle_msgs.srv import GetState
from rcdl_msgs.msg import Audio
from rcdl_ros import audio
from rcdl_ros.managed import ManagedNode


class AudioCapture(ManagedNode):
    def __init__(self):
        super().__init__("audio_capture")
        self.declare_parameter("device", "default")
        self.declare_parameter("file", "")
        self.declare_parameter("loop", False)
        self.declare_parameter("exit_at_end", False)
        self.declare_parameter("subscribers", 1)
        self.declare_parameter("wait_for", "")
        self.declare_parameter("block", 0.1)
        self.proc = None
        self.thread = None
        self.stopping = threading.Event()
        self.start()

    def configure(self):
        self.device = self.get_parameter("device").value
        self.file = self.get_parameter("file").value
        self.loop = self.get_parameter("loop").value
        self.exit_at_end = self.get_parameter("exit_at_end").value
        self.subscribers = self.get_parameter("subscribers").value
        self.wait_for = [t.strip() for t in self.get_parameter("wait_for").value.split(",") if t.strip()]
        self.state_clients = {n: self.create_client(GetState, f"{n}/get_state") for n in self.wait_for}
        self.block = int(round(self.get_parameter("block").value * audio.RATE))
        self.pcm = audio.read_wav(self.file) if self.file else None
        self.pub = self.create_publisher(Audio, "audio", QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))

    def activate(self):
        self.stopping.clear()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def deactivate(self):
        self.stopping.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        if self.thread:
            self.thread.join(timeout=5)
        self.thread = None

    def cleanup(self):
        self.pcm = None
        self.destroy_publisher(self.pub)

    def running(self):
        return rclpy.ok() and not self.stopping.is_set()

    def run(self):
        try:
            self.play_file() if self.file else self.record()
        except Exception as e:  # (the node stays up and says why there is no sound)
            if self.running():
                self.get_logger().error(str(e))

    def send(self, pcm, captured):
        self.pub.publish(audio.to_msg(pcm, captured.to_msg()))

    def play_file(self):
        pcm = self.pcm
        self.get_logger().info(f"{self.file}: {len(pcm) / audio.RATE:.1f} s")
        # What goes out before a subscriber is there is lost to it: the speech nodes take a few
        # seconds to load their models.
        def waiting():
            return self.pub.get_subscription_count() < self.subscribers or \
                not all(self.active(n) for n in self.wait_for)
        while self.running() and waiting():
            time.sleep(0.1)
        time.sleep(0.5)
        while self.running():
            t0 = time.monotonic()
            for i in range(0, len(pcm), self.block):
                due = t0 + (i + self.block) / audio.RATE
                time.sleep(max(0.0, due - time.monotonic()))  # (a block goes out once it has been "heard")
                if not self.running():
                    return
                self.send(pcm[i:i + self.block], self.get_clock().now())
            if not self.loop:
                break
        if self.exit_at_end and self.running():
            time.sleep(0.5)
            rclpy.try_shutdown()

    def active(self, name):
        """Is the managed node `name` active (asked through its lifecycle service)?"""
        cli = self.state_clients[name]
        if not cli.service_is_ready():
            return False
        fut = cli.call_async(GetState.Request())
        t = time.monotonic()
        while not fut.done() and time.monotonic() - t < 2.0:
            time.sleep(0.02)
        return fut.done() and fut.result() is not None and fut.result().current_state.label == "active"

    def record(self):
        cmd = ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(audio.RATE), "-c", "1", "-t", "raw"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.get_logger().info(f"recording from {self.device}")
        size = self.block * 2
        while self.running():
            data = self.proc.stdout.read(size)
            if not data:
                raise RuntimeError("arecord stopped: " + self.proc.stderr.read().decode(errors="replace").strip())
            now = self.get_clock().now()
            pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            # (the block's first sample was captured a block's time ago)
            self.send(pcm, now - Duration(seconds=len(pcm) / audio.RATE))

    def destroy_node(self):
        self.stopping.set()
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
