# SPDX-License-Identifier: Apache-2.0
"""What RCDL's launch files share: the component container they load the nodes into.

An isolated container: every node in it has an executor and a thread of its own. Nodes compute at
the same time (a decoder, a model, an encoder), and none waits on another's callbacks; and the
container's own service, which loads the nodes, is never kept waiting by a node at full load (in a
multi-threaded container that happened: an executor spun on a model node's frames, ready but not
yet takeable, and the next component never loaded).
"""
import os

from launch_ros.actions import ComposableNodeContainer

__all__ = ["container", "npu_cores"]

# ROS 2 up to Kilted has an executable per kind of container; from Lyrical on, one takes options.
_OLDER = ("humble", "iron", "jazzy", "kilted")


def npu_cores(compatible="/proc/device-tree/compatible"):
    """NPU cores of this board's chip, as rcdl.npu_core_count() counts them: 2 on an RK3576, 1 on an
    RK356x, else 3."""
    try:
        with open(compatible, "rb") as f:
            names = f.read().split(b"\0")
    except OSError:
        return 3
    if any(n.startswith(b"rockchip,rk3576") for n in names):
        return 2
    return 1 if any(n.startswith((b"rockchip,rk3566", b"rockchip,rk3568", b"rockchip,rk3562")) for n in names) else 3


def container(nodes, name="rcdl", namespace=""):
    """A ComposableNodeContainer for `nodes` (ComposableNode descriptions): isolated, or the kind
    RCDL_ROS_CONTAINER names (single: one thread for every node; multi: a multi-threaded executor
    shared by them)."""
    kind = os.environ.get("RCDL_ROS_CONTAINER", "isolated")
    if kind not in ("isolated", "single", "multi"):
        raise RuntimeError(f"RCDL_ROS_CONTAINER: isolated, single or multi, not {kind}")
    if os.environ.get("ROS_DISTRO", "") in _OLDER:
        exe = {"isolated": "component_container_isolated", "single": "component_container",
               "multi": "component_container_mt"}[kind]
        args = []
    else:
        exe = "component_container"
        args = {"isolated": ["--isolated"], "single": [],
                "multi": ["--executor-type", "multi-threaded"]}[kind]
    return ComposableNodeContainer(name=name, namespace=namespace, package="rclcpp_components", executable=exe,
                                   arguments=args, output="screen", composable_node_descriptions=nodes)
