"""The C++ tokenizer (src/llm/tokenizer.cc) against Hugging Face's `tokenizers`.

Compiles ``tests/native/tokenizer_driver.cc`` with the real implementation and
asks it to encode and decode the same inputs as the Python `tokenizers`
library loaded with the same tokenizer.json. The synthetic tokenizers cover the
pipelines of the model families RCDL converts:

  * byte-level BPE with the GPT-style Split regex (LFM3's and Qwen3.5's
    variants; Qwen3.5's NFC normalizer; DeepSeek's punctuation/whitespace
    split with trailing-newline rules), added tokens special and not;
  * byte-fallback BPE with a Replace normalizer and the ByteFallback/Strip
    decoder (PaddleOCR-VL's ERNIE tokenizer, Nanbeige's);
  * ignore_merges (LFM3).

Set RCDL_TEST_TOKENIZERS to a colon-separated list of real tokenizer.json
files to also check those (on a machine that has a model checkout).

Pure logic: runs anywhere with a C++17 compiler and the `tokenizers` package.
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import pytest
from _cxx import build

ROOT = Path(__file__).resolve().parents[1]
tokenizers = pytest.importorskip("tokenizers")
import tokenizers as _tk  # noqa: E402


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    return build(tmp_path_factory.mktemp("bin") / "tokenizer_driver",
                 ["src/llm/tokenizer.cc", "tests/native/tokenizer_driver.cc", "src/core/status.cc"])


# tokenizers 1.0 refuses some of the files made up here and reads overlapping added tokens that take the space
# beside them in another way; on the converted models' own tokenizer files it agrees with 0.22 and with ours.
made_up = pytest.mark.skipif(hasattr(_tk.Tokenizer, "compile"), reason="made-up files are compared with tokenizers 0.x")


def _load_module(name):  # (by file: `import rcdl` needs the compiled extension)
    spec = importlib.util.spec_from_file_location(name, ROOT / "python" / "rcdl" / "llm" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tokenizer(path):
    tok = _tk.Tokenizer.from_file(str(path))
    return tok if hasattr(tok, "encode") else tok.compile()  # (tokenizers 1.0 moved them)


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
# DeepSeek's tokenizer.json stores actual CR/LF characters in its Split regex (see
# kDeepseek in src/llm/tokenizer.cc); punctuation runs keep trailing newlines.
GPT_DEEPSEEK = (
    '[!"#$%&\'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?'
    '[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+'
)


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
    tok = _tokenizer(tok_path)
    for t, line in zip(texts, lines):
        want = tok.encode(t, add_special_tokens=False).ids
        got = [int(x) for x in line.split(",") if x]
        assert got == want, f"encode {t!r}: want {want}, got {got}"
    for ids, line in zip(decodes, lines[len(texts):]):
        want = tok.decode(ids, skip_special_tokens=False)
        got = bytes.fromhex(line).decode("utf-8")
        assert got == want, f"decode {ids}: want {want!r}, got {got!r}"


def _decodes_for(tok_path: Path, seed: int = 7):
    tok = _tokenizer(tok_path)
    size = 1 + max(json.loads(Path(tok_path).read_text(encoding="utf-8"))["model"]["vocab"].values())
    size = max([size, *(a["id"] + 1 for a in json.loads(Path(tok_path).read_text(encoding="utf-8"))["added_tokens"])])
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
    ("deepseek", (GPT_DEEPSEEK, None, False)),
    ("ignore", (GPT_LFM, None, True)),
])
def test_synthetic_bytelevel(driver, tmp_path, kind, args):
    pat, norm, ignore = args
    p = _bytelevel(tmp_path, f"{kind}.json", pat, normalizer=norm, ignore_merges=ignore)
    _run(driver, p, TEXTS, _decodes_for(p))


@pytest.mark.parametrize("pattern", [GPT_DEEPSEEK, GPT_DEEPSEEK.replace("\r\n", r"\r\n")], ids=["literal", "escaped"])
def test_deepseek_split_boundaries(driver, tmp_path, pattern):
    # Include merges across boundaries too. A byte-only vocabulary by itself
    # would give the same ids even if the split were removed.
    p = _bytelevel(tmp_path, "deepseek.json", pattern)
    spec = json.loads(p.read_text())
    model = spec["model"]
    vocab = model["vocab"]
    b2u = _byte_to_unicode()
    texts = ["!abc", " !abc", "abc?\r\n", "a\r\n\tb", "ab?\n b", "1a", "12a",
             "x!!\n\n", "y \t\n  a", "中!abβ", "é\u0301\n  z", "🧭\r\n"]
    for text in texts:
        chars = [b2u[b] for b in text.encode()]
        for a, b in zip(chars, chars[1:]):
            if a + b not in vocab:
                vocab[a + b] = len(vocab)
                model["merges"].append([a, b])
    _run(driver, _write(tmp_path, "deepseek.json", spec), texts, [])


@made_up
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
    """Tokenizer::loadModel merges tokenizer_config.json's added_tokens_decoder, as Hugging Face's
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
    # rcdl.llm in Python reads the same tokens
    ours = _load_module("_tokenizer").load_tokenizer(str(path))
    assert ours.encode(text, add_special_tokens=False).ids == [int(x) for x in proc.stdout.strip().split(",") if x]
    listed = json.loads((tmp_path / "tokenizer_config.json").read_text())
    listed["added_tokens_decoder"] = {"99999": listed["added_tokens_decoder"].pop(str(think_id))}
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(listed))
    with pytest.raises(ValueError, match="tokenizer_config.json says 99999"):  # (the library would give it another id)
        _load_module("_tokenizer").load_tokenizer(str(path))


SPARK = ("[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+|"
         " ?[\\p{P}\\p{S}]+|[\r\n]|\\s+(?!\\S)|\\s+")
CJK = "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"
ALPHABET = ("  \n\r\t\'sStTrReEvVlLdDmM019.,!<>|_-\u017f\u00e9e\u0301\u0323\u0327\u00c5\u212b\u1100\u1161\u11a8\uac00\u0660"
            "\u00b2\u2167\u4e00\u3042\u30a2\uff01\u3000\x85\x1c\u200b\u2028\U0001f600\U00016d40\u0f73\u0958\u2581")


def _random_text(rng, extra=(), n=40):
    return "".join(rng.choice(extra) if extra and rng.random() < 0.1 else rng.choice(ALPHABET)
                   for _ in range(rng.randint(0, n)))


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("pre", [GPT_LFM, GPT_QWEN35, SPARK, CJK, r"\p{N}{1,3}", "digits", GPT_DEEPSEEK], ids=range(7))
@made_up
def test_random_bytelevel(driver, tmp_path, pre, seed):
    """Random merges, added tokens of every kind, all the splits: the ids Hugging Face's library gives."""
    rng = random.Random(seed)
    b2u = _byte_to_unicode()
    vocab, merges = {b2u[b]: b for b in range(256)}, []
    texts = ["".join(b2u[b] for b in _random_text(rng).encode()) for _ in range(60)]
    for _ in range(300):
        t = rng.choice([t for t in texts if len(t) > 3])
        i = rng.randrange(len(t) - 2)
        a = next(t[i:i + n] for n in (3, 2, 1) if t[i:i + n] in vocab)
        rest = t[i + len(a):]
        b = next((rest[:n] for n in (4, 2, 1) if len(rest) >= n and rest[:n] in vocab), None)
        if b and a + b not in vocab:
            vocab[a + b] = len(vocab)
            merges.append([a, b])
    words = ["<a>", "<a>b", "\u00e9", "e\u0301", "<|x|>", "word", "\u212b", " <", "01"]
    words = [w for w in words if w not in vocab]
    added = [{"id": len(vocab) + i, "content": w, "single_word": False, "lstrip": rng.random() < 0.3,
              "rstrip": rng.random() < 0.3, "normalized": rng.random() < 0.4, "special": rng.random() < 0.5}
             for i, w in enumerate(words)]
    split = ({"type": "Digits", "individual_digits": True} if pre == "digits" else
             {"type": "Split", "pattern": {"Regex": pre}, "behavior": "Isolated", "invert": False})
    level = {"type": "ByteLevel", "add_prefix_space": rng.random() < 0.3, "trim_offsets": False, "use_regex": False}
    p = _write(tmp_path, "r.json", {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
        "normalizer": rng.choice([None, {"type": "NFC"}]), "post_processor": None, "decoder": level,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [split, level]},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                  "ignore_merges": rng.random() < 0.3, "vocab": vocab, "merges": merges}})
    # An added token that the normalizer changes ("e" + a combining accent): tokenizers 0.23 decodes it to a
    # replacement character, 0.22 and ours to its text. None of the published models has one, so its decoding is left out.
    changed = {t["id"] for t in added if t["normalized"] and unicodedata.normalize("NFC", t["content"]) != t["content"]}
    decodes = [ids for ids in _decodes_for(p, seed) if not changed & set(ids)]
    _run(driver, p, [_random_text(rng, words) for _ in range(400)], decodes)


@pytest.mark.parametrize("seed", range(12))
def test_random_metaspace(driver, tmp_path, seed):
    rng = random.Random(seed)
    spec = json.loads(_metaspace(tmp_path, "m.json").read_text(encoding="utf-8"))
    model = spec["model"]
    model["fuse_unk"], model["byte_fallback"] = rng.random() < 0.5, rng.random() < 0.6
    for w in ["<unk>", *rng.sample(list(ALPHABET), 12)]:
        model["vocab"].setdefault(w, max(model["vocab"].values()) + 1)
    base = max(model["vocab"].values())
    for i, a in enumerate(spec["added_tokens"]):  # (<unk> is the first)
        a["id"] = base + i if i else model["vocab"]["<unk>"]
    spec["pre_tokenizer"]["prepend_scheme"] = rng.choice(["first", "always", "never"])
    spec["decoder"] = rng.choice([spec["decoder"], {"type": "Metaspace", "replacement": "\u2581", "split": False,
                                                    "prepend_scheme": rng.choice(["first", "always", "never"])}, None])
    p = _write(tmp_path, "r.json", spec)
    _run(driver, p, [_random_text(rng, ["<think>", "hello", "world", "<s>"]) for _ in range(400)],
         _decodes_for(p, seed))


def test_long_pieces_are_not_quadratic(driver, tmp_path):
    """A Metaspace tokenizer merges the whole text as one piece; NFC sorts one long run of marks."""
    text = "hello world " * 20000
    r = subprocess.run([str(driver), str(_metaspace(tmp_path, "m.json"))], input=f"E {text.encode().hex()}\n",
                       text=True, capture_output=True, timeout=20)
    assert r.returncode == 0 and r.stdout.count(",") > 1000
    marks = "a" + "\u0301\u0323" * 50000
    p = _bytelevel(tmp_path, "n.json", GPT_QWEN35, normalizer={"type": "NFC"})
    r = subprocess.run([str(driver), str(p)], input=f"E {marks.encode().hex()}\n", text=True, capture_output=True,
                       timeout=20)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("change", [
    lambda s: s["model"]["vocab"].update(x=-1), lambda s: s["model"]["vocab"].update(x=1 << 40),
    lambda s: s["model"]["vocab"].update(x=1.5), lambda s: s["model"]["merges"].append(["h", "nowhere"]),
    lambda s: s["model"]["merges"].append("h"), lambda s: s["added_tokens"][0].update(id=1 << 30),
    lambda s: s["added_tokens"][0].update(id=-5), lambda s: s["added_tokens"][0].update(single_word=True), lambda s: s.update(model=[]),
    lambda s: s.update(pre_tokenizer={"type": "Whitespace"}), lambda s: s["model"].update(dropout=0.25),
    lambda s: s["model"].update(dropout={"p": 0.25})], ids=range(12))
def test_files_that_are_refused(driver, tmp_path, change):
    path = _bytelevel(tmp_path, "t.json", GPT_LFM)
    spec = json.loads(path.read_text(encoding="utf-8"))
    change(spec)
    r = subprocess.run([str(driver), str(_write(tmp_path, "bad.json", spec))], input="S\n", text=True,
                       capture_output=True)
    assert r.returncode == 1 and "ERROR" in r.stderr, (r.returncode, r.stdout, r.stderr)
