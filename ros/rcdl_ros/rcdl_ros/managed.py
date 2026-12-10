# SPDX-License-Identifier: Apache-2.0
"""Every RCDL node is a managed (lifecycle) node that starts itself unless told not to.

    class MyNode(ManagedNode):
        def __init__(self):
            super().__init__("my_node")
            self.declare_parameter("model", "")
            self.start()                              # (the last line)

        def configure(self):                          # the parameters read, the model loaded
            self.model = load(self.get_parameter("model").value)
            self.pub = self.create_publisher(String, "out", 10)

        def activate(self):                           # take input: subscriptions made here go at deactivate
            self.subscribe(String, "in", self.on_in, 10)

        def cleanup(self):                            # let go of what configure took
            self.model = None

With the parameter `autostart` (true by default) the node configures and activates itself as it
starts, and a failure there ends it with the message. With autostart:=false it waits in
`unconfigured` for a lifecycle manager or `ros2 lifecycle set`.
"""
from __future__ import annotations

from rclpy.lifecycle import Node, State, TransitionCallbackReturn

__all__ = ["ManagedNode"]

_OK = TransitionCallbackReturn.SUCCESS


class ManagedNode(Node):
    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)
        self.declare_parameter("autostart", True)
        self._subscriptions_made: list = []
        self._error = ""

    def start(self) -> None:
        """The last line of the node's own constructor."""
        if not self.get_parameter("autostart").value:
            self.get_logger().info("autostart is off: waiting to be configured and activated")
            return
        if self.trigger_configure() != _OK or self.trigger_activate() != _OK:
            raise RuntimeError(self._error or f"{self.get_name()}: could not start")

    def subscribe(self, kind, topic, callback, qos, **kwargs):
        """A subscription for while the node is active (made in activate(); gone at deactivate)."""
        sub = self.create_subscription(kind, topic, callback, qos, **kwargs)
        self._subscriptions_made.append(sub)
        return sub

    # What a node does at each transition: override these.
    def configure(self) -> None:
        pass

    def activate(self) -> None:
        pass

    def deactivate(self) -> None:
        pass

    def cleanup(self) -> None:
        pass

    def _run(self, step, fn) -> TransitionCallbackReturn:
        try:
            fn()
            return _OK
        except Exception as e:  # (the transition fails and says why; the node stays where it was)
            self._error = f"{self.get_name()}: {e}"
            self.get_logger().error(f"{step}: {e}")
            return TransitionCallbackReturn.FAILURE

    def _unsubscribe(self) -> None:
        for sub in self._subscriptions_made:
            self.destroy_subscription(sub)
        self._subscriptions_made = []

    def on_configure(self, state: State) -> TransitionCallbackReturn:
        r = self._run("configure", self.configure)
        if r != _OK:
            self._run("cleanup", self.cleanup)  # (what configure had taken)
        return r

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        r = self._run("activate", self.activate)
        if r != _OK:
            self._unsubscribe()
        return r

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self._unsubscribe()
        return self._run("deactivate", self.deactivate)

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self._unsubscribe()
        return self._run("cleanup", self.cleanup)

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        if state.label == "active":
            self.on_deactivate(state)
        if state.label != "unconfigured":
            self.on_cleanup(state)
        return _OK

    def on_error(self, state: State) -> TransitionCallbackReturn:
        self._unsubscribe()
        self._run("deactivate", self.deactivate)
        self._run("cleanup", self.cleanup)
        return _OK
