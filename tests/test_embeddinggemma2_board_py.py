"""On-board EmbeddingGemma 2 text-tower test (RK3588, RCDL 0.15.0+).

The tower is the fp16 `.rnpu` of scripts/embeddinggemma2_export.py, driven
through the C++/Python TextEmbedder task: token embeddings [1,128,512] (looked
up and scaled by the zero-dependency tokenizer + bf16 table) and an attention
mask [1,128] in, one mean-pooled, L2-normalised [768] vector out.

- the pure-python tokenizer's ids and masks equal the committed reference
  (transformers 5.20.2, tests/fixtures/embeddinggemma2_text_ref.npz);
- query and document vectors equal the host fp32 ONNX reference at cosine
  0.9999+;
- an EmbeddingBank over the 24 board document vectors answers the 8 queries at
  top-1 for all of them (same as the host reference), with the same top-3.

Staged under models/embeddinggemma2/ (see docs/MODELS.md, "EmbeddingGemma 2's
text tower on the board"): eg2_text_128_fp16.rnpu, eg2_emb_table_bf16.npy,
tokenizer.json. Skips when they are not there.

    PYTHONPATH=build:python pytest -s tests/test_embeddinggemma2_board_py.py
"""
import os
import sys

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_DIR = os.path.join(_MODELS, "embeddinggemma2")
_MODEL = os.path.join(_DIR, "eg2_text_128_fp16.rnpu")
_TABLE = os.path.join(_DIR, "eg2_emb_table_bf16.npy")
_TOKENIZER = os.path.join(_DIR, "tokenizer.json")
_REF = os.path.join(_REPO, "tests", "fixtures", "embeddinggemma2_text_ref.npz")

pytestmark = pytest.mark.skipif(
    not (os.path.exists(_MODEL) and os.path.exists(_TABLE) and os.path.exists(_TOKENIZER)),
    reason="EmbeddingGemma 2 text tower not staged in %s (eg2_text_128_fp16.rnpu, "
           "eg2_emb_table_bf16.npy, tokenizer.json)" % _DIR)

sys.path.insert(0, os.path.join(_REPO, "scripts"))
from embeddinggemma2_tokenizer import GemmaTokenizer  # noqa: E402
import embeddinggemma2_text as T  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    return GemmaTokenizer(_TOKENIZER)


@pytest.fixture(scope="module")
def table():
    return T.load_table(_TABLE)


@pytest.fixture(scope="module")
def ref():
    return np.load(_REF, allow_pickle=False)


@pytest.fixture(scope="module")
def tower():
    return rcdl.Engine(_MODEL).text_embedder()


def _embed(tower, tok, table, texts, kind):
    return T.embed_texts(texts, tok, table, lambda te, m: tower.embed(te, m), kind=kind)


def test_tower_shape(tower):
    assert (tower.dim, tower.seq, tower.hidden) == (768, 128, 512)


def test_tokenizer_matches_host_reference(tok, ref):
    for tag, kind in (("q", "query"), ("d", "document")):
        texts = [str(t) for t in ref[tag + "_texts"]]
        ids, mask = [], []
        for t in texts:
            i, m = tok.encode(T.PREFIX[kind] + t, True, 128, True)
            ids.append(i)
            mask.append(m)
        assert np.array_equal(np.asarray(ids, np.int64), ref[tag + "_ids"]), tag
        assert np.array_equal(np.asarray(mask, np.float32), ref[tag + "_mask"]), tag


def test_query_vectors_match_host_fp32(tower, tok, table, ref):
    q = _embed(tower, tok, table, [str(t) for t in ref["q_texts"]], "query")
    assert q.shape == (len(ref["q_texts"]), 768) and q.dtype == np.float32
    assert np.isfinite(q).all()
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)
    cos = (q.astype(np.float64) * ref["q_ref"]).sum(1)
    print("  query cosine to host f32: min %.6f mean %.6f" % (cos.min(), cos.mean()))
    assert cos.min() > 0.9999


def test_document_vectors_match_host_fp32(tower, tok, table, ref):
    d = _embed(tower, tok, table, [str(t) for t in ref["d_texts"]], "document")
    assert d.shape == (len(ref["d_texts"]), 768) and np.isfinite(d).all()
    cos = (d.astype(np.float64) * ref["d_ref"]).sum(1)
    print("  document cosine to host f32: min %.6f mean %.6f" % (cos.min(), cos.mean()))
    assert cos.min() > 0.9999


def test_embedding_bank_retrieval(tower, tok, table, ref):
    q = _embed(tower, tok, table, [str(t) for t in ref["q_texts"]], "query")
    d = _embed(tower, tok, table, [str(t) for t in ref["d_texts"]], "document")
    bank = rcdl.EmbeddingBank()
    for j, v in enumerate(d):
        bank.add([float(x) for x in v], str(j))
    gold = [int(g) for g in ref["gold"]]
    host_sim = ref["q_ref"].astype(np.float64) @ ref["d_ref"].astype(np.float64).T
    hits = 0
    for i in range(len(gold)):
        res = bank.search([float(x) for x in q[i]], 3)
        top = [int(r.label) for r in res]
        want = [int(j) for j in np.argsort(-host_sim[i])[:3]]
        print("  %-26s top3=%s (host %s)" % (str(ref["q_texts"][i])[:26], top, want))
        assert top == want, "board ranking differs from the host reference"
        hits += int(top[0] == gold[i])
    assert hits == len(gold)


def test_embed_text_helper_and_mask_norm(tower, tok, table, ref):
    text = str(ref["q_texts"][0])
    ids, mask = tok.encode(T.PREFIX["query"] + text, True, 128, True)
    te, m = T.text_embedding(table, np.asarray(ids, np.int64), np.asarray(mask, np.float32))
    v = np.asarray(rcdl.embed_text(tower, te, m), np.float32)
    assert v.shape == (768,) and abs(float(np.linalg.norm(v)) - 1.0) < 1e-5
    assert float(v @ ref["q_ref"][0]) > 0.9999


def test_wrong_input_shape_is_rejected(tower, tok, table, ref):
    text = str(ref["q_texts"][0])
    ids, mask = tok.encode(T.PREFIX["query"] + text, True, 128, True)
    te, m = T.text_embedding(table, np.asarray(ids, np.int64), np.asarray(mask, np.float32))
    with pytest.raises(Exception):
        tower.embed(te[:, :64, :], m)
    with pytest.raises(Exception):
        tower.embed(te, m[:, :64])
