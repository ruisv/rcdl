#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""rcdl_ros speech_recognizer: speech to text on the NPU. Sound in on `audio` (rcdl_msgs/Audio,
16 kHz); a voice activity detector (Silero) cuts it into utterances, each is recognised (Paraformer:
Mandarin, and English words in it) and its text goes out on `text` (std_msgs/String). Not while
`speaking` (std_msgs/Bool, from audio_player) is true.

Parameters:
  models (string, "models")       where the model files are (scripts/fetch_models.sh)
  after_wake_word (bool, false)   listen only after a wake word (`wake_word`, std_msgs/String, from
                                  wake_word), for one utterance
  listen_timeout (double, 5.0)    (after_wake_word) seconds to wait for it
  autostart (bool, true)          false: wait for a lifecycle manager (configure loads the models)
"""
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

import rcdl
from rcdl_msgs.msg import Audio
from rcdl_ros import audio
from rcdl_ros.managed import ManagedNode


class SpeechRecognizer(ManagedNode):
    def __init__(self):
        super().__init__("speech_recognizer")
        self.declare_parameter("models", "models")
        self.declare_parameter("after_wake_word", False)
        self.declare_parameter("listen_timeout", 5.0)
        self.qos = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.start()

    def configure(self):
        models = self.get_parameter("models").value
        self.after_wake = self.get_parameter("after_wake_word").value
        self.timeout = self.get_parameter("listen_timeout").value
        self.vad = rcdl.VadSegmenter(*audio.model_files(models, "vad"))
        self.asr = rcdl.ParaformerAsr.from_files(*audio.model_files(models, "asr"))
        self.pub = self.create_publisher(String, "text", self.qos)

    def activate(self):
        self.awake = not self.after_wake
        self.listen_until = 0.0
        self.muted = False
        self.vad.reset()
        self.subscribe(Bool, "speaking", self.on_speaking, self.qos)
        if self.after_wake:
            self.subscribe(String, "wake_word", self.on_wake, self.qos)
        self.subscribe(Audio, "audio", self.on_audio, self.qos)
        self.get_logger().info("listening" + (" after a wake word" if self.after_wake else ""))

    def cleanup(self):
        self.vad = self.asr = None
        self.destroy_publisher(self.pub)

    def on_speaking(self, msg):
        if msg.data and not self.muted:
            self.vad.reset()
        self.muted = msg.data

    def on_wake(self, msg):
        self.awake = True
        self.listen_until = time.monotonic() + self.timeout
        self.vad.reset()

    def on_audio(self, msg):
        if self.muted or not self.awake:
            return
        for seg in self.vad.feed(audio.from_msg(msg)):
            t0 = time.perf_counter()
            text = self.asr.transcribe(seg.pcm).text
            ms = (time.perf_counter() - t0) * 1000
            self.get_logger().info(f"heard '{text}' ({len(seg.pcm) / audio.RATE:.1f} s, {ms:.0f} ms to recognise)")
            if text.strip():
                self.pub.publish(String(data=text))
            if self.after_wake:
                self.awake = False  # (one utterance a wake word)
                return
        if self.after_wake and not self.vad.in_speech and time.monotonic() > self.listen_until:
            self.get_logger().info("nothing said after the wake word")
            self.awake = False


def main():
    rclpy.init()
    node = SpeechRecognizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
