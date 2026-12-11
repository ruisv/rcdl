# SPDX-License-Identifier: Apache-2.0
"""Frames from an RCDL node in a Python (rclpy) node, without a copy.

    from rcdl_ros.frames import FrameSubscriber

    def on_frame(frame):
        with frame:                       # give the buffer back when done
            y = frame.numpy()             # the frame's own memory, read-only
            print(frame.width, frame.height, frame.format, y.mean())

    sub = FrameSubscriber(node, "image", on_frame)

A frame is the publisher's dma-buf: `frame.fd` is this process's descriptor of it (for an API
that takes a dma-buf), `frame.numpy()` maps it. Close the frame
(or use `with`) as soon as you are done with it: the publisher keeps each frame for the
subscribers that hold it, and takes the oldest back from one that holds too many. Copy
(`frame.numpy().copy()`) what must outlive the frame.

Publishers on another machine, and ones that are not RCDL nodes, are not seen here: subscribe
to their plain sensor_msgs/Image topic the usual way.
"""
from __future__ import annotations

import array
import mmap
import os
import socket
import threading
from typing import Callable, Optional

import numpy as np
from rcdl_msgs.msg import FrameRef
from rclpy.qos import QoSProfile, ReliabilityPolicy

__all__ = ["Frame", "FrameSubscriber"]

_PACKED = {"BGR888": 3, "RGB888": 3, "BGRA8888": 4, "RGBA8888": 4, "GRAY8": 1}


def _host_id() -> str:
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return socket.gethostname()


class Frame:
    """One frame: header, width, height, format (RCDL's name: NV12, BGR888, ...), wstride (the
    row stride in pixels), hstride (the plane height in rows), size (bytes), fd (the dma-buf);
    yuv_range ("full", "studio", "auto": not known) and yuv_matrix ("bt601", "bt709", "auto") of
    a YUV frame, as its source says them."""

    def __init__(self, ref: FrameRef, fd: int, release: Callable[[int], None]):
        self.header = ref.header
        self.width, self.height = ref.width, ref.height
        self.wstride, self.hstride = ref.wstride, ref.hstride
        self.format, self.size, self.fd = ref.format, ref.size, fd
        self.yuv_range, self.yuv_matrix = ref.yuv_range or "auto", ref.yuv_matrix or "auto"
        self._token, self._release = ref.token, release
        self._map: Optional[mmap.mmap] = None

    def numpy(self) -> np.ndarray:
        """The pixels, mapped (not copied), read-only. A packed format gives [height, width,
        channels] ([height, width] for GRAY8); NV12 / NV21 give the whole buffer as rows of
        `wstride` bytes: the first `height` rows are luma, the chroma plane starts at row
        `hstride`."""
        if self.fd < 0:
            raise ValueError("the frame was closed")
        if self._map is None:
            self._map = mmap.mmap(self.fd, self.size, mmap.MAP_SHARED, mmap.PROT_READ)
        buf = np.frombuffer(self._map, dtype=np.uint8)
        c = _PACKED.get(self.format)
        if c is None:
            return buf[: (self.size // self.wstride) * self.wstride].reshape(-1, self.wstride)
        rows = buf[: self.hstride * self.wstride * c].reshape(self.hstride, self.wstride, c)[: self.height, : self.width]
        return rows[:, :, 0] if c == 1 else rows

    def close(self) -> None:
        """Lets go of the frame: unmaps it, closes the descriptor, tells the publisher."""
        if self.fd < 0:
            return
        if self._map is not None:
            try:
                self._map.close()
            except BufferError:  # (an array from numpy() is still around: the map lives until it goes)
                pass
            self._map = None
        os.close(self.fd)
        self.fd = -1
        self._release(self._token)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 (interpreter shutdown)
            pass


class _Channel:
    """This subscriber's connection to one publisher's frame channel."""

    def __init__(self, endpoint: str, depth: int):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.sock.connect("\0" + endpoint)
        self.depth = depth
        self.cond = threading.Condition()
        self.fds: "dict[int, int]" = {}
        self.dead = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            while True:
                data, fds, _, _ = socket.recv_fds(self.sock, 8, 1)
                if not data:
                    break
                if len(data) != 8 or not fds:
                    for fd in fds:
                        os.close(fd)
                    continue
                token = int.from_bytes(data, "little")
                with self.cond:
                    self.fds[token] = fds[0]
                    while len(self.fds) > self.depth:  # never asked for: back it goes
                        old = min(self.fds)
                        os.close(self.fds.pop(old))
                        self.release(old)
                    self.cond.notify_all()
        except OSError:
            pass
        with self.cond:
            self.dead = True
            self.cond.notify_all()

    def take(self, token: int, wait: float = 0.02) -> int:
        with self.cond:
            self.cond.wait_for(lambda: token in self.fds or self.dead, wait)
            for old in [t for t in self.fds if t < token]:
                os.close(self.fds.pop(old))
                self.release(old)
            return self.fds.pop(token, -1)

    def release(self, token: int) -> None:
        try:
            self.sock.send(array.array("Q", [token]).tobytes(), socket.MSG_DONTWAIT)
        except OSError:
            pass


class FrameSubscriber:
    """Calls `callback(frame)` for every frame an RCDL node on this machine publishes on
    `topic` (its `<topic>/rcdl`)."""

    def __init__(self, node, topic: str, callback: Callable[[Frame], None], depth: int = 4):
        self._node, self._callback, self._depth = node, callback, depth
        self._channels: "dict[str, Optional[_Channel]]" = {}
        self._host = _host_id()
        self.frames = 0   # frames delivered
        self.missed = 0   # references whose buffer did not come (the first after connecting)
        qos = QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE)
        self._sub = node.create_subscription(FrameRef, topic.rstrip("/") + "/rcdl", self._on_ref, qos)

    def _on_ref(self, ref: FrameRef) -> None:
        if ref.host != self._host:
            return
        ch = self._channels.get(ref.endpoint)
        if ch is not None and ch.dead:
            ch = None
        if ch is None:
            try:
                self._channels[ref.endpoint] = _Channel(ref.endpoint, self._depth + 1)
            except OSError as e:
                self._node.get_logger().warning(f"frame channel {ref.endpoint}: {e}", throttle_duration_sec=5.0)
            self.missed += 1  # (this frame was sent before the channel knew of this subscriber)
            return
        fd = ch.take(ref.token)
        if fd < 0:
            self.missed += 1
            return
        self.frames += 1
        self._callback(Frame(ref, fd, ch.release))
