#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""rcdl_ros speech_synthesizer: text to speech on the NPU (Matcha + Vocos: Mandarin, and English
words in it). Text in on `say` (std_msgs/String); its sound out on `speech` (rcdl_msgs/Audio,
16 kHz mono), one message for each text, in the order they came.

Parameters:
  models (string, "models")   where the model files are (scripts/fetch_models.sh)
"""
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

import rcdl
from rcdl_msgs.msg import Audio
from rcdl_ros import audio


class SpeechSynthesizer(Node):
    def __init__(self):
        super().__init__("speech_synthesizer")
        models = self.declare_parameter("models", "models").value
        self.tts = rcdl.TextToSpeech.from_files(*audio.model_files(models, "tts"))
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(Audio, "speech", qos)
        self.create_subscription(String, "say", self.on_text, qos)
        self.get_logger().info("ready")

    def on_text(self, msg):
        if not msg.data.strip():
            return
        t0 = time.perf_counter()
        pcm = self.tts.synthesize(msg.data).pcm
        ms = (time.perf_counter() - t0) * 1000
        self.get_logger().info(f"'{msg.data}': {len(pcm) / audio.RATE:.1f} s of speech in {ms:.0f} ms")
        self.pub.publish(audio.to_msg(pcm, self.get_clock().now().to_msg()))


def main():
    rclpy.init()
    node = SpeechSynthesizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
