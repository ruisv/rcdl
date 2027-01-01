"""EmbeddingGemma 2 text side: host-side tests (no board, no model weights for most).

- the pure-python Gemma tokenizer (scripts/embeddinggemma2_tokenizer.py) against a
  small synthetic tokenizer.json: BPE, byte fallback, added tokens, the
  special-token-preserving truncation and the right-padded attention mask;
- against the committed reference ids from transformers 5.20.2 when the real
  tokenizer.json is staged (RCDL_MODELS/embeddinggemma2/tokenizer.json, or
  RCDL_EMBEDDINGGEMMA2_TOKENIZER);
- the bf16 word-embedding table decode and the query/document prefix handling of
  scripts/embeddinggemma2_text.py, driven with a fake tower (no onnxruntime).

The board end-to-end test is tests/test_embeddinggemma2_board_py.py.

    pytest -s tests/test_embeddinggemma2.py
"""
import json
import os
import sys

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO, "scripts"))
from embeddinggemma2_tokenizer import GemmaTokenizer  # noqa: E402
import embeddinggemma2_text as T  # noqa: E402

_FIX = os.path.join(_REPO, "tests", "fixtures")
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_TOKENIZER = os.environ.get("RCDL_EMBEDDINGGEMMA2_TOKENIZER",
                            os.path.join(_MODELS, "embeddinggemma2", "tokenizer.json"))
_SEQ = 128


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """A tiny tokenizer.json with the same pipeline shape as the real one."""
    d = tmp_path_factory.mktemp("eg2tok")
    p = d / "tokenizer.json"
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "\u2581": 4, "a": 5,
             "b": 6, "c": 7, "\u2581a": 8, "ab": 9, "\u2581ab": 10, "abc": 11,
             "<0x7A>": 30, "<|image|>": 20}
    merges = [["\u2581", "a"], ["a", "b"], ["\u2581a", "b"], ["ab", "c"]]
    doc = {
        "model": {"type": "BPE", "dropout": 0, "unk_token": "<unk>",
                  "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "fuse_unk": False, "byte_fallback": True, "ignore_merges": False,
                  "vocab": vocab, "merges": merges},
        "added_tokens": [{"id": 2, "content": "<bos>", "special": True},
                         {"id": 1, "content": "<eos>", "special": True},
                         {"id": 0, "content": "<pad>", "special": True},
                         {"id": 3, "content": "<unk>", "special": True},
                         {"id": 20, "content": "<|image|>", "special": True}],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
        "pre_tokenizer": None, "post_processor": None, "decoder": None,
    }
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return str(p)


def test_bpe_uses_one_best_merge_at_a_time(synthetic):
    tok = GemmaTokenizer(synthetic)
    assert tok.encode("ab", add_special_tokens=False) == [9]       # a+b -> ab
    assert tok.encode("abc", add_special_tokens=False) == [11]     # ab+c -> abc
    assert tok.encode("a ab", add_special_tokens=False) == [5, 10]  # a, meta+a+b
    assert tok.encode("a b", add_special_tokens=False) == [5, 4, 6]  # space -> meta, no merge


def test_byte_fallback_and_unknown(synthetic):
    tok = GemmaTokenizer(synthetic)
    assert tok.encode("z", add_special_tokens=False) == [30]  # <0x7A>
    # an unknown character whose byte tokens are missing becomes <unk>
    assert tok.encode("\u00e9", add_special_tokens=False) == [3, 3]


def test_added_tokens_split_first(synthetic):
    tok = GemmaTokenizer(synthetic)
    assert tok.encode("a<|image|>b") == [2, 5, 20, 6, 1]


def test_specials_and_empty(synthetic):
    tok = GemmaTokenizer(synthetic)
    assert tok.encode("") == [2, 1]
    assert tok.encode("")[0] == 2
    ids, mask = tok.encode("", True, 8, True)
    assert ids == [2, 1, 0, 0, 0, 0, 0, 0] and mask == [1, 1, 0, 0, 0, 0, 0, 0]


def test_truncation_keeps_bos_and_eos(synthetic):
    tok = GemmaTokenizer(synthetic)
    ids, mask = tok.encode("a" * 200, True, 10, True)
    assert ids[0] == 2 and ids[-1] == 1
    assert ids == [2] + [5] * 8 + [1]
    assert sum(mask) == 10
    # without the special tokens the window is a plain [:max_len]
    assert tok.encode("a" * 200, add_special_tokens=False, max_len=10) == [5] * 10


@pytest.mark.skipif(not os.path.exists(_TOKENIZER),
                    reason="EmbeddingGemma 2 tokenizer.json not staged (models/embeddinggemma2/)")
def test_python_tokenizer_matches_transformers_reference():
    doc = json.load(open(os.path.join(_FIX, "embeddinggemma2_tokenizer.json"), encoding="utf-8"))
    tok = GemmaTokenizer(_TOKENIZER)
    for item in doc["items"]:
        assert tok.encode(item["text"], True) == item["ids"], item["text"][:60]
        ids, mask = tok.encode(item["text"], True, doc["max_len"], True)
        assert ids == item["ids128"] and mask == item["mask128"], item["text"][:60]


def test_bf16_table_decode(tmp_path):
    # bf16 storage bits: 1.0, 2.0 / -2.0, 1.0
    bits = np.array([[0x3F80, 0x4000], [0xC000, 0x3F80]], np.uint16)
    p = tmp_path / "table_bf16.npy"
    np.save(p, bits)
    kind, table = T.load_table(str(p))
    te, mask = T.text_embedding((kind, table), np.array([0, 1]), np.array([1.0, 1.0], np.float32))
    want = np.array([[1.0, 2.0], [-2.0, 1.0]], np.float32) * np.float32(512 ** 0.5)
    assert kind == "bf16"
    assert te.shape == (1, 2, 2) and np.array_equal(te[0], want)
    assert mask.shape == (1, 2) and mask.dtype == np.float32

    p32 = tmp_path / "table_f32.npy"
    scaled = want.astype(np.float32) * np.float32(1.0)
    np.save(p32, scaled)
    kind32, t32 = T.load_table(str(p32))
    te2, _ = T.text_embedding((kind32, t32), np.array([0, 1]), np.array([1.0, 1.0], np.float32))
    assert kind32 == "f32" and np.array_equal(te2[0], scaled)


def test_prefixes_and_pipeline_with_a_fake_tower(synthetic):
    tok = GemmaTokenizer(synthetic)
    table = np.arange(1, 64 * 8 + 1, dtype=np.float32).reshape(64, 8)
    calls = []

    def fake_run(te, mask):
        calls.append((te.copy(), mask.copy()))
        return np.ones(768, np.float32)

    vecs = T.embed_texts(["ab", "a b"], tok, ("f32", table), fake_run, kind="query", seq=64)
    assert vecs.shape == (2, 768)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)

    ids, mask = tok.encode(T.PREFIX["query"] + "ab", True, 64, True)
    want_te, want_mask = T.text_embedding(("f32", table), np.asarray(ids, np.int64),
                                          np.asarray(mask, np.float32))
    assert np.array_equal(calls[0][0], want_te) and np.array_equal(calls[0][1], want_mask)
    assert not np.array_equal(calls[1][0], want_te)  # "a b" is another sequence

    # a document takes the other prefix
    T.embed_texts(["ab"], tok, ("f32", table), fake_run, kind="document", seq=64)
    ids_d, mask_d = tok.encode(T.PREFIX["document"] + "ab", True, 64, True)
    want_te_d, want_mask_d = T.text_embedding(("f32", table), np.asarray(ids_d, np.int64),
                                              np.asarray(mask_d, np.float32))
    assert np.array_equal(calls[2][0], want_te_d)
    assert not np.array_equal(calls[2][0], calls[0][0])


def test_kind_prefixes_are_the_model_card_strings():
    assert T.PREFIX["query"] == "task: search result | query: "
    assert T.PREFIX["document"] == "title: none | text: "
    assert T.PREFIX["plain"] == ""
