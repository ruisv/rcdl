"""The types of rcdl_msgs are the ones that were released: by their type hashes, which ROS 2 compares
between a publisher and a subscriber. Needs the built workspace, no board.

A type whose hash has changed is another type: nodes and bags of an earlier release no longer match
it. A new type gets a line in type_hashes.txt:

    python ros/rcdl_ros/test/test_interfaces.py > ros/rcdl_msgs/type_hashes.txt
"""
import json
import os

import pytest

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rcdl_msgs", "type_hashes.txt")


def built():
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory("rcdl_msgs")
    out = {}
    for kind in ("msg", "srv", "action"):
        folder = os.path.join(share, kind)
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
            if name.endswith(".json"):
                own = f"rcdl_msgs/{kind}/{name[:-5]}"
                with open(os.path.join(folder, name)) as f:
                    out[own] = next(t["hash_string"] for t in json.load(f)["type_hashes"] if t["type_name"] == own)
    return out


def test_the_types_are_the_released_ones():
    pytest.importorskip("rcdl_msgs", reason="build the ROS workspace first")
    if not os.path.isfile(TABLE):
        pytest.skip("run it from the repository")
    with open(TABLE) as f:
        want = dict(line.split() for line in f if line.strip())
    got = built()
    if not got:
        pytest.skip("this ROS 2 release has no type hashes")
    assert got == want


if __name__ == "__main__":
    for name, value in sorted(built().items()):
        print(name, value)
