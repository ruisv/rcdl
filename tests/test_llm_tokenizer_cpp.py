"""The C++ tokenizer (src/llm/tokenizer.cc) against Hugging Face's `tokenizers`.

Compiles ``tests/native/tokenizer_driver.cc`` with the real implementation and
asks it to encode and decode the same inputs as the Python `tokenizers`
library loaded with the same tokenizer.json. The synthetic tokenizers cover the
pipelines of the model families RCDL converts:

  * byte-level BPE with the GPT-style Split regex (LFM3's and Qwen3.5's
    variants; Qwen3.5's NFC normalizer), added tokens special and not;
  * byte-fallback BPE with a Replace normalizer and the ByteFallback/Strip
    decoder (PaddleOCR-VL's ERNIE tokenizer, Nanbeige's);
  * ignore_merges (LFM3).

Set RCDL_TEST_TOKENIZERS to a colon-separated list of real tokenizer.json
files to also check those (on a machine that has a model checkout).

Pure logic: runs anywhere with a C++17 compiler and the `tokenizers` package.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
tokenizers = pytest.importorskip("tokenizers")
from tokenizers import Tokenizer  # noqa: E402


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "tokenizer_driver"
    try:
        subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(ROOT / "include"), "-I", str(ROOT / "src" / "llm"),
                        str(ROOT / "src" / "llm" / "tokenizer.cc"),
                        str(ROOT / "tests" / "native" / "tokenizer_driver.cc"), "-o", str(out)],
                       check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    return out


# ── synthetic tokenizers ──────────────────────────────────────────────────────────────

def _byte_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


GPT_LFM = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
           r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
GPT_QWEN35 = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
              r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def _write(tmp: Path, name: str, spec: dict) -> Path:
    p = tmp / name
    p.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    return p


def _bytelevel(tmp: Path, name: str, pattern: str, normalizer=None, ignore_merges: bool = False) -> Path:
    b2u = _byte_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    merges = []
    for a, b in [("h", "e"), ("he", "l"), ("hel", "l"), ("hell", "o"), ("Ġ", "w"), ("Ġw", "o"), ("Ġwo", "r"),
                 ("Ġwor", "l"), ("Ġworl", "d"), ("l", "o"), ("lo", "w"), ("w", "o"), ("o", "r"), ("r", "l"), ("l", "d")]:
        if a + b not in vocab:
            vocab[a + b] = len(vocab)
            merges.append([a, b])
    if ignore_merges:
        for w in ["hello", "world", "Ġworld", "he", "lo"]:
            if w not in vocab:
                vocab[w] = len(vocab)
    base = len(vocab)
    added = [
        {"id": base, "content": "<|im_end|>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True},
        {"id": base + 1, "content": "<think>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": False},
        {"id": base + 2, "content": "</think>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": False},
    ]
    return _write(tmp, name, {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": normalizer,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": ignore_merges, "vocab": vocab, "merges": merges},
    })


def _metaspace(tmp: Path, name: str) -> Path:
    words = ["▁", "h", "e", "l", "o", "w", "r", "d", "▁h", "he", "ll", "lo", "▁w", "or", "ld", "▁hello",
             "▁world", "▁▁"] + [f"<0x{b:02X}>" for b in range(256)]
    vocab = {w: i for i, w in enumerate(words)}
    merges = [m for m in [["▁", "h"], ["h", "e"], ["l", "l"], ["l", "o"], ["▁", "w"], ["o", "r"], ["l", "d"],
                          ["he", "ll"], ["▁h", "ello"], ["▁w", "orld"], ["▁", "▁"]]
              if m[0] in vocab and m[1] in vocab and m[0] + m[1] in vocab]
    base = len(vocab)
    added = [
        {"id": base, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True},
        {"id": base + 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True},
        {"id": base + 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True},
        {"id": base + 3, "content": "<think>", "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": False},
    ]
    return _write(tmp, name, {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": [{"type": "Replace", "pattern": {"String": " "},
                                                             "content": "▁"}]},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": False},
        "post_processor": {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}],
                           "pair": [{"Sequence": {"id": "A", "type_id": 0}},
                                    {"Sequence": {"id": "B", "type_id": 1}}], "special_tokens": {}},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<unk>", "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": True, "byte_fallback": True, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
    })


TEXTS = ["", "hello world", "hello", "Hello!", "It's 3:45pm, isn't it?", "a  b", "  hi ", "line1\nline2\n\n  end",
         "你好，世界！12345", "emoji 😀👍", "café", "cafe\u0301", "a\u0301\u0327", "x<think>y</think>z",
         "<|im_end|>\n", "hello <|im_end|> world", "<think>hello</think>", "▁ hello  123456", "e\u0301\u0323",
         "ß\n\t ", "  ", "\r\n", "a<function=x", "<|endoftext|><|im_start|>"]


def _run(driver: Path, tok_path: Path, texts, decodes):
    inp = ["E " + (t.encode("utf-8").hex() or "-") for t in texts]
    inp += ["D " + ",".join(map(str, ids)) for ids in decodes]
    proc = subprocess.run([str(driver), str(tok_path)], input="\n".join(inp) + "\n", text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == len(texts) + len(decodes)
    tok = Tokenizer.from_file(str(tok_path))
    for t, line in zip(texts, lines):
        want = tok.encode(t, add_special_tokens=False).ids
        got = [int(x) for x in line.split(",") if x]
        assert got == want, f"encode {t!r}: want {want}, got {got}"
    for ids, line in zip(decodes, lines[len(texts):]):
        want = tok.decode(ids, skip_special_tokens=False)
        got = bytes.fromhex(line).decode("utf-8")
        assert got == want, f"decode {ids}: want {want!r}, got {got!r}"


def _decodes_for(tok_path: Path, seed: int = 7):
    tok = Tokenizer.from_file(str(tok_path))
    size = tok.get_vocab_size(with_added_tokens=True)
    rng = random.Random(seed)
    out = [[i] for i in range(size)]
    for _ in range(150):
        out.append([rng.randrange(size) for _ in range(rng.randint(1, 12))])
    # byte-fallback runs: every kind of UTF-8 (valid runs and runs that are not)
    byte_ids = [tok.token_to_id(f"<0x{b:02X}>") for b in range(256)]
    byte_ids = [i for i in byte_ids if i is not None]
    if byte_ids:
        for bs in [[0x3B, 0xB8], [0xF0, 0x9F, 0x98], [0xF0, 0x9F, 0x98, 0x80], [0xE4, 0xBD, 0xA0, 0xFF],
                   [0xE4, 0xBD, 0xA0, 0x3B], [0x41, 0x80, 0x42]]:
            out.append([tok.token_to_id(f"<0x{b:02X}>") for b in bs])
    return out


@pytest.mark.parametrize("kind,args", [
    ("lfm", (GPT_LFM, None, False)),
    ("qwen35", (GPT_QWEN35, {"type": "NFC"}, False)),
    ("ignore", (GPT_LFM, None, True)),
])
def test_synthetic_bytelevel(driver, tmp_path, kind, args):
    pat, norm, ignore = args
    p = _bytelevel(tmp_path, f"{kind}.json", pat, normalizer=norm, ignore_merges=ignore)
    _run(driver, p, TEXTS, _decodes_for(p))


def test_synthetic_metaspace_bytefallback(driver, tmp_path):
    p = _metaspace(tmp_path, "sp.json")
    _run(driver, p, TEXTS + ["</think>", "h e l l o", "\u0301"], _decodes_for(p))


def test_synthetic_split_number_kinds(driver, tmp_path):
    # \p{N}{1,3} and \p{N}+ splits (MiniCPM5's tokenizer)
    for name, pat in [("n13", r"\p{N}{1,3}"), ("nplus", r"\p{N}+")]:
        p = _bytelevel(tmp_path, name + ".json", pat)
        _run(driver, p, TEXTS + ["1234", "1234567890"], _decodes_for(p))


def test_real_tokenizers_from_env(driver):
    paths = [x for x in os.environ.get("RCDL_TEST_TOKENIZERS", "").split(":") if x]
    if not paths:
        pytest.skip("set RCDL_TEST_TOKENIZERS=path/tokenizer.json[:...] to check real tokenizers")
    rng = random.Random(11)
    texts = TEXTS + ["".join(rng.choice("abcXYZ019 .,'!\n\t中文测试😀") for _ in range(rng.randint(0, 25)))
                     for _ in range(100)]
    for path in paths:
        _run(driver, Path(path), texts, _decodes_for(Path(path)))


def test_load_model_adds_tokenizer_config_added_tokens(driver, tmp_path):
    """Tokenizer::load_model merges tokenizer_config.json's added_tokens_decoder, as Hugging Face's
    AutoTokenizer does (a real StartLux-Decision 0.8B tokenizer.json lacks <think> / </think> that its
    tokenizer_config.json lists)."""
    path = _bytelevel(tmp_path, "tokenizer.json", GPT_QWEN35)
    spec = json.loads(path.read_text(encoding="utf-8"))
    think_id = next(a["id"] for a in spec["added_tokens"] if a["content"] == "<think>")
    spec["added_tokens"] = [a for a in spec["added_tokens"] if a["content"] != "<think>"]
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "model.json").write_text(json.dumps({"tokenizer": {"file": "tokenizer.json"}}))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {
        str(think_id): {"content": "<think>", "lstrip": False, "normalized": False, "rstrip": False,
                        "single_word": False, "special": False}}}))
    text = "x<think>y"
    proc = subprocess.run([str(driver), "--model", str(tmp_path)], input="E " + text.encode().hex() + "\n",
                          text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert [int(x) for x in proc.stdout.strip().split(",") if x][1] == think_id
    raw = subprocess.run([str(driver), str(path)], input="E " + text.encode().hex() + "\n", text=True,
                         capture_output=True)
    assert think_id not in [int(x) for x in raw.stdout.strip().split(",") if x]
