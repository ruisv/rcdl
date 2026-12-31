# SPDX-License-Identifier: Apache-2.0
"""What RCDL's launch files share: the component container they load the nodes into.

An isolated container: every node in it has an executor and a thread of its own. Nodes compute at
the same time (a decoder, a model, an encoder), and none waits on another's callbacks; and the
container's own service, which loads the nodes, is never kept waiting by a node at full load (in a
multi-threaded container that happened: an executor spun on a model node's frames, ready but not
yet takeable, and the next component never loaded).
"""
import glob
import os

from launch_ros.actions import ComposableNodeContainer

__all__ = ["container", "npu_cores"]

# ROS 2 up to Kilted has an executable per kind of container; from Lyrical on, one takes options.
_OLDER = ("humble", "iron", "jazzy", "kilted")


def npu_cores(compatible="/proc/device-tree/compatible", devices="/sys/bus/platform/devices",
              cells="/proc/device-tree/npu@fdab0000/nvmem-cell-names"):
    """NPU cores of this board's chip, as rcdl.npu_core_count() counts them: 2 on an RK3576 and on an
    RK3588 whose third core is off (RK3583), 1 on an RK356x, else 3. Where the
    device tree says nothing (Docker hides it), the NPU's own entry in sysfs does."""
    def cores(names):
        for chips, n in (((b"3588", b"3582", b"3583"), 3), ((b"3576",), 2), ((b"3566", b"3567", b"3568", b"3562"), 1)):
            if any(name.startswith(tuple(b"rockchip,rk" + c for c in chips)) for name in names):
                return n
        return 0

    def read(path):
        try:
            with open(path, "rb") as f:
                return f.read()
        except OSError:
            return b""

    found = cores(read(compatible).split(b"\0"))
    if not found:
        # (each device's first name, the most specific; an NPU by that name, not by the entry's)
        lines = [k for u in glob.glob(os.path.join(devices, "*", "uevent")) for k in read(u).splitlines()]
        first = [k.partition(b"=")[2] for k in lines if k.startswith(b"OF_COMPATIBLE_0=")]
        found = cores([n for n in first if n.endswith(b"-rknpu") or b"-rknn-core" in n])
    return 2 if found == 3 and b"cores" in read(cells).split(b"\0") else found or 3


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
