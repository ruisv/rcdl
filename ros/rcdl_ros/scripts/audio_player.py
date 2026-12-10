#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""rcdl_ros audio_player: rcdl_msgs/Audio from `speech` to a loudspeaker (ALSA, through `aplay`),
or each piece to a .wav file. While it plays, `speaking` (std_msgs/Bool) is true: the speech
nodes do not listen then, so a robot does not hear itself.

Parameters:
  device (string, "default")  the ALSA playback device (`aplay -L` lists them)
  output_dir (string, "")     write speech_001.wav, speech_002.wav ... here instead of playing
  autostart (bool, true)      false: wait for a lifecycle manager
"""
import os
import queue
import subprocess
import threading

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool

from rcdl_msgs.msg import Audio
from rcdl_ros import audio
from rcdl_ros.managed import ManagedNode


class AudioPlayer(ManagedNode):
    def __init__(self):
        super().__init__("audio_player")
        self.declare_parameter("device", "default")
        self.declare_parameter("output_dir", "")
        self.count = 0
        self.todo = queue.Queue()
        self.qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        threading.Thread(target=self.run, daemon=True).start()
        self.start()

    def configure(self):
        self.device = self.get_parameter("device").value
        self.output_dir = self.get_parameter("output_dir").value
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)
        self.speaking = self.create_publisher(Bool, "speaking", self.qos)

    def activate(self):
        self.subscribe(Audio, "speech", self.todo.put, self.qos)

    def cleanup(self):
        self.destroy_publisher(self.speaking)

    def run(self):
        while rclpy.ok():
            msg = self.todo.get()
            pcm = np.asarray(msg.samples, dtype=np.float32)
            self.count += 1
            if self.output_dir:
                # (nobody hears a file: `speaking` stays false)
                path = os.path.join(self.output_dir, f"speech_{self.count:03d}.wav")
                audio.write_wav(path, pcm, msg.sample_rate)
                self.get_logger().info(f"{path}: {len(pcm) / msg.sample_rate:.1f} s")
                continue
            self.speaking.publish(Bool(data=True))
            try:
                pcm16 = (np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2")
                subprocess.run(["aplay", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(msg.sample_rate),
                                "-c", str(msg.channels), "-t", "raw"], input=pcm16.tobytes(), check=True,
                               stderr=subprocess.PIPE)
            except (OSError, subprocess.CalledProcessError) as e:
                err = getattr(e, "stderr", b"") or b""
                self.get_logger().error(f"aplay: {e} {err.decode(errors='replace').strip()}")
            finally:
                if self.todo.empty():
                    self.speaking.publish(Bool(data=False))


def main():
    rclpy.init()
    node = AudioPlayer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
