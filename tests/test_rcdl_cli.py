"""rcdl-cli without a model or an NPU: what it prints for --version and --help, and what it says about mistakes.
Needs the built program (RCDL_CLI, or build/rcdl-cli)."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CLI = Path(os.environ.get("RCDL_CLI", ROOT / "build" / "rcdl-cli"))
pytestmark = pytest.mark.skipif(not CLI.is_file(), reason="rcdl-cli is not built (RCDL_CLI names another place)")


def run(*args):
    r = subprocess.run([str(CLI), *map(str, args)], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    return r.returncode, r.stdout, r.stderr


def test_version_and_help():
    text = (ROOT / "CMakeLists.txt").read_text()
    version = text.split("project(rcdl", 1)[1].split("VERSION", 1)[1].split(")")[0].strip()
    assert run("--version") == (0, f"rcdl-cli {version}\n", "")
    code, out, err = run("--help")
    assert code == 0 and not err and out.startswith("usage: rcdl-cli")
    assert max(map(len, out.splitlines())) <= 90


@pytest.mark.parametrize("args,said", [
    ([], "--model MODEL_DIR is required"), (["-m"], "-m needs a value"), (["-m", "x", "--temperture", "1"], "unknown option"),
    (["-m", "x", "-n", "0"], "--predict"), (["-m", "x", "-n", "ten"], "not an integer: ten"),
    (["-m", "x", "--top-p", "1.5"], "--top-p"), (["-m", "x", "--temp", "nan"], "not a number"),
    (["-m", "x", "--chunk", "1"], "--chunk"), (["-m", "x", "-t", "0"], "--threads"),
    (["-m", "x", "--tokenize"], "need --prompt"), (["-m", "x", "--image", "a.png"], "--image needs --prompt")])
def test_wrong_options(args, said):
    code, out, err = run(*args)
    assert code == 2 and not out
    assert said in err and "--help" in err


def test_a_directory_that_is_no_model(tmp_path):
    for path, said in ((tmp_path / "none", "no model directory"), (Path(__file__), "is a file"),
                       (tmp_path, "has no model.json")):
        code, out, err = run("-m", path, "-p", "hi")
        assert code == 1 and not out and err.count("\n") == 1
        assert said in err and str(path) in err
