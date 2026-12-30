"""Shared on-board model/image resolution for the end-to-end tests.

Every `.rknn` lives in the repo-local `models/` directory (gitignored, populated
by `scripts/fetch_models.sh`) and every sample image in `data/images/`, so the
board tests carry no absolute paths and no board-specific asset locations. Both
roots are env-overridable: `RCDL_MODELS`, `RCDL_IMAGES`.

A test that needs a model it cannot find SKIPS — the suite must stay green on a
machine that has only some of the registry staged. The reason names the file that
was looked for. Tests write the RK3588's names; find_model() turns them into the
files for the chip they run on.
"""

import os
import re

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
IMAGES = os.environ.get("RCDL_IMAGES", os.path.join(_REPO, "data", "images"))


def _chip():
    """The chip's name in model files, from the device tree: "rk3588", "rk3576", ... or "" elsewhere."""
    try:
        with open("/proc/device-tree/compatible", "rb") as f:
            names = f.read().split(b"\0")
    except OSError:
        return ""
    return next((n[9:15].decode() for n in names if n.startswith(b"rockchip,rk3")), "")


CHIP = _chip()
_TAG = re.compile(r"_rk\d{4}(?=\.(?:rknn|rnpu)$)")


def _open_wanted():
    """RCDL_OPEN_NPU as rcdl.Engine reads it."""
    return os.environ.get("RCDL_OPEN_NPU", "") not in ("", "0")


def names_for_chip(name, rknn_only=False):
    """The files that may stand for `name` on this chip, the best one first.

    An `.rknn` is made for one chip, so `x_rk3588.rknn` stands for `x_rk3576.rknn` on an RK3576; the
    RK3588's file is never taken there. An `.rnpu` runs on both chips whatever its name says. With
    RCDL_OPEN_NPU set an `.rknn` name also means the `.rnpu`, which is what Engine would load then
    (not with `rknn_only`, for tests that need librknnrt itself).
    """
    own = _TAG.sub("_" + CHIP, name) if CHIP else name
    if name.endswith(".rnpu"):
        return list(dict.fromkeys([own, name]))
    if not name.endswith(".rknn") or rknn_only or not _open_wanted():
        return [own]
    rnpu = [n[:-5] + ".rnpu" for n in (own, name)]
    if own != name and not os.path.isfile(os.path.join(MODELS, rnpu[0])):
        return [rnpu[1], own]  # (Engine would run own on librknnrt, although the .rnpu is there under the other name)
    return list(dict.fromkeys([own, *rnpu]))


def _candidates(names, rknn_only=False):
    return list(dict.fromkeys(c for n in names for c in ([n] if os.path.isabs(n) else names_for_chip(n, rknn_only))))


def find_model(*names, rknn_only=False):
    """First of `names` that exists under MODELS, for this chip (names_for_chip()), else None.

    Several names are accepted because the same network reaches the board under
    slightly different file names depending on how it was converted.
    """
    for n in _candidates(names, rknn_only):
        p = os.path.join(MODELS, n)  # (an absolute n stays as it is)
        if os.path.isfile(p):
            return p
    return None


def model_path(name):
    """find_model(), or where the file for this chip would be: for a module's constants, whose
    tests are skipped when it does not exist."""
    return find_model(name) or os.path.join(MODELS, _candidates([name])[0])


def missing(*paths):
    """The reason to skip: which files of `paths` are not there."""
    return "model not staged: " + ", ".join(os.path.basename(p) for p in paths if not os.path.exists(p)) + " (scripts/fetch_models.sh)"


def require_model(*names, rknn_only=False):
    import pytest
    p = find_model(*names, rknn_only=rknn_only)
    if p is None:
        pytest.skip(f"model not staged in {MODELS}: {' | '.join(_candidates(names, rknn_only))} "
                    f"(run scripts/fetch_models.sh)")
    return p


def find_image(name):
    if os.path.isabs(name):
        return name
    return os.path.join(IMAGES, name)


def require_image(name):
    import pytest
    p = find_image(name)
    if not os.path.isfile(p):
        pytest.skip(f"sample image missing: {p}")
    return p


def load_bgr(name):
    """Read a sample image as an HxWx3 uint8 BGR array (needs OpenCV)."""
    import pytest
    cv2 = pytest.importorskip("cv2", reason="OpenCV needed to decode the sample images")
    img = cv2.imread(require_image(name), cv2.IMREAD_COLOR)
    if img is None:
        pytest.skip(f"could not decode {name}")
    return img


# COCO-80 in YOLO export order — mirrors rcdl::cocoClassNames().
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def open_backend(model_path):
    """Whether rcdl.Engine(model_path) runs on the open NPU backend: an .rnpu
    path, or RCDL_OPEN_NPU=1 with an .rnpu beside the .rknn."""
    if model_path.endswith(".rnpu"):
        return True
    return os.environ.get("RCDL_OPEN_NPU") == "1" and os.path.isfile(os.path.splitext(model_path)[0] + ".rnpu")
