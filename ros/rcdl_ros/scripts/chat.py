#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""rcdl_ros chat: a language model (RCDL's own, on the NPU) answering in ROS.

Two ways to ask it:
  - a topic: a request on `text` (std_msgs/String, what speech_recognizer gives); the answer goes
    out on `reply` (std_msgs/String) a sentence at a time, as each is written (what
    speech_synthesizer takes: the first sentence is spoken while the rest is still being written),
    and whole on `reply/full`;
  - an action, `chat` (rcdl_msgs/action/Chat): the answer comes back as feedback while it is
    written, whole as the result; a request can be cancelled.
Requests on the topic keep a conversation (the last `history` exchanges); an action's request is
answered on its own, after the system prompt.

Parameters:
  model (string, "")          a converted model's directory (python -m rcdl.llm.convert; docs/LLM.md)
  server (string, "")         instead: the address of a model served elsewhere (http://host:8000,
                              python -m rcdl.llm.serve), e.g. on another board
  system (string)             the system prompt
  max_new_tokens (int, 256)   history (int, 4)
  max_context (int, 4096)     (model) tokens of context
  autostart (bool, true)      false: wait for a lifecycle manager (configure loads the model, cleanup
                              lets go of it)
"""
import re
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from rcdl_msgs.action import Chat
from rcdl_ros.managed import ManagedNode

SYSTEM = "你是一个机器人上的语音助手。用一两句简短的口语回答，不用列表和符号。"
# A sentence ends here; a long clause at a comma too (it is spoken sooner).
_END = re.compile(r"[。！？；!?;\n]|[，,](?<=.{11})")


def sentences(pieces):
    """Text pieces as they are written -> whole sentences, each as soon as it ends."""
    buf = ""
    for piece in pieces:
        buf += piece
        while True:
            m = _END.search(buf)
            if not m:
                break
            cut = m.end()
            if buf[:cut].strip():
                yield buf[:cut].strip()
            buf = buf[cut:]
    if buf.strip():
        yield buf.strip()


class ChatNode(ManagedNode):
    def __init__(self):
        super().__init__("chat")
        self.declare_parameter("model", "")
        self.declare_parameter("server", "")
        self.declare_parameter("system", SYSTEM)
        self.declare_parameter("max_new_tokens", 256)
        self.declare_parameter("history", 4)
        self.declare_parameter("max_context", 4096)
        self.lock = threading.Lock()  # (one model: one request at a time)
        self.group = ReentrantCallbackGroup()
        self.qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        self.action = None
        self.start()

    def configure(self):
        model = self.get_parameter("model").value
        self.server = self.get_parameter("server").value
        self.system = self.get_parameter("system").value
        self.max_new = self.get_parameter("max_new_tokens").value
        self.keep = self.get_parameter("history").value
        max_context = self.get_parameter("max_context").value
        if not model and not self.server:
            raise RuntimeError("chat: set `model` to a converted model's directory, or `server` to an address")
        self.history = []
        t0 = time.perf_counter()
        if self.server:
            from rcdl.llm import client
            self.client = client
            self.llm = None
            where = self.server
        else:
            from rcdl import llm
            self.llm = llm.load(model, max_context=max_context)
            where = model
            # The system prompt once now, kept: every request starts from it, and the first is as
            # quick as the rest. (The template needs a question after it; only its part is kept.)
            warm = [{"role": "system", "content": self.system}, {"role": "user", "content": "你好"}]
            ids = self.llm.chat_ids(warm)
            list(self.llm.generate_ids(ids, max_new_tokens=1, save_at=self.llm.system_length(warm, ids)))
        self.get_logger().info(f"{where}: ready in {time.perf_counter() - t0:.1f} s")
        self.reply = self.create_publisher(String, "reply", self.qos)
        self.full = self.create_publisher(String, "reply/full", self.qos)

    def activate(self):
        self.subscribe(String, "text", self.on_text, self.qos, callback_group=self.group)
        self.action = ActionServer(self, Chat, "chat", self.on_goal, callback_group=self.group,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT)

    def deactivate(self):
        if self.action is not None:
            self.action.destroy()
            self.action = None

    def cleanup(self):
        with self.lock:  # (after the request being answered, if any)
            self.llm = None
            self.history = []
        self.destroy_publisher(self.reply)
        self.destroy_publisher(self.full)

    def stream(self, messages, max_new):
        if self.llm is None:
            return self.client.stream_chat(self.server, messages, max_tokens=max_new)
        return self.llm.stream_chat(messages, max_new_tokens=max_new)

    def on_text(self, msg):
        if not msg.data.strip():
            return
        with self.lock:
            messages = [{"role": "system", "content": self.system}] + self.history + \
                       [{"role": "user", "content": msg.data}]
            t0 = time.perf_counter()
            text, first = "", None
            pieces = self.stream(messages, self.max_new)

            def tracked():
                nonlocal text
                for p in pieces:
                    text += p
                    yield p
            for s in sentences(tracked()):
                if first is None:
                    first = time.perf_counter() - t0
                self.reply.publish(String(data=s))
            text = text.strip()
            self.full.publish(String(data=text))
            self.get_logger().info(f"'{msg.data}' -> '{text}' (first sentence {1000 * (first or 0):.0f} ms, "
                                   f"all {time.perf_counter() - t0:.1f} s)")
            self.history += [{"role": "user", "content": msg.data}, {"role": "assistant", "content": text}]
            self.history = self.history[-2 * self.keep:] if self.keep > 0 else []

    def on_goal(self, handle):
        req = handle.request
        result = Chat.Result()
        with self.lock:
            messages = [{"role": "system", "content": self.system}, {"role": "user", "content": req.prompt}]
            t0 = time.perf_counter()
            text = ""
            for piece in self.stream(messages, req.max_new_tokens or self.max_new):
                if handle.is_cancel_requested:
                    handle.canceled()
                    result.reply = text
                    result.seconds = time.perf_counter() - t0
                    return result
                text += piece
                handle.publish_feedback(Chat.Feedback(text=piece))
        handle.succeed()
        result.reply = text.strip()
        result.seconds = time.perf_counter() - t0
        return result


def main():
    rclpy.init()
    node = ChatNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
