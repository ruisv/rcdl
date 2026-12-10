#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""rcdl_ros wake_word: keyword spotting on the NPU. Sound in on `audio` (rcdl_msgs/Audio, 16 kHz);
each keyword heard out on `wake_word` (std_msgs/String, the keyword's text). Not while
`speaking` (std_msgs/Bool, from audio_player) is true.

Parameters:
  models (string, "models")   where the model files are (scripts/fetch_models.sh)
  keywords (string)           one a line, "phones @text": the model's phones (pinyin initials and
                              finals with tones, or English BPE pieces), then what to call it.
                              Default: 你好小车 and 小车小车
  reply (string, "")          something to say when a keyword is heard ("我在。"): published on
                              `say` (std_msgs/String) for speech_synthesizer
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

import rcdl
from rcdl_msgs.msg import Audio
from rcdl_ros import audio

KEYWORDS = "n ǐ h ǎo x iǎo ch ē @你好小车\nx iǎo ch ē x iǎo ch ē @小车小车\n"


class WakeWord(Node):
    def __init__(self):
        super().__init__("wake_word")
        models = self.declare_parameter("models", "models").value
        keywords = self.declare_parameter("keywords", KEYWORDS).value
        self.reply = self.declare_parameter("reply", "").value
        self.kws = rcdl.KeywordSpotter(*audio.model_files(models, "kws"), keywords)
        self.muted = False
        qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = self.create_publisher(String, "wake_word", qos)
        self.say = self.create_publisher(String, "say", qos)
        self.create_subscription(Bool, "speaking", self.on_speaking, qos)
        self.create_subscription(Audio, "audio", self.on_audio, qos)
        self.get_logger().info(f"listening for {', '.join(self.kws.keywords)}")

    def on_speaking(self, msg):
        if msg.data and not self.muted:
            self.kws.reset()
        self.muted = msg.data

    def on_audio(self, msg):
        if self.muted:
            return
        pcm = audio.from_msg(msg)
        for d in self.kws.feed(pcm):
            self.get_logger().info(f"heard '{d.keyword}'")
            self.pub.publish(String(data=d.keyword))
            if self.reply:
                self.say.publish(String(data=self.reply))
            # (start afresh: the same keyword is not reported twice from one utterance)
            self.kws.reset()


def main():
    rclpy.init()
    node = WakeWord()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
