"""rcdl.llm.front says so when it listens to the network. Needs the module, no board and no model.

    PYTHONPATH=build:python pytest tests/test_llm_front.py
"""

import json
import signal

import pytest

rcdl_py = pytest.importorskip("rcdl_py", reason="rcdl_py not importable (build it first)")


@pytest.mark.parametrize("args,warned", [([], True), (["--host", "192.0.2.7"], True), (["--host", "127.0.0.1"], False),
                                         (["--host", "localhost"], False)])
def test_a_warning_when_the_network_can_connect(monkeypatch, capsys, tmp_path, args, warned):
    from rcdl.llm import front

    served = []

    class Model:
        @staticmethod
        def load(path, **kw):
            return Model()

        def serve_front(self, host, port):
            served.append((host, port))

    (tmp_path / "model.json").write_text(json.dumps({"config": {"layers": 24}}))
    monkeypatch.setattr(rcdl_py, "LlmModel", Model)
    before = signal.getsignal(signal.SIGINT)
    try:
        front.main([str(tmp_path), *args])
    finally:
        signal.signal(signal.SIGINT, before)
    out = capsys.readouterr()
    assert served == [(args[1] if args else "0.0.0.0", 8001)] and "layers 0..11 of 24" in out.out
    assert ("no password" in out.err) == warned
