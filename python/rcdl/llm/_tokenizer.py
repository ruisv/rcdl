"""Opens a converted model's tokenizer with Hugging Face's tokenizers package."""
from __future__ import annotations

import json
import os


def load_tokenizer(path: str):
    """A tokenizer.json, as an object with encode, decode, get_vocab, id_to_token and token_to_id:
    tokenizers 0.x's Tokenizer itself; from 1.0 on, its compiled form, where 1.0 moved them."""
    from tokenizers import Tokenizer
    spec, ids = _with_config_tokens(path)
    tok = Tokenizer.from_str(json.dumps(spec, ensure_ascii=False)) if ids else Tokenizer.from_file(path)
    tok = tok if hasattr(tok, "encode") else tok.compile()
    for content, i in ids.items():  # (the library numbers added tokens itself)
        if tok.token_to_id(content) != i:
            raise ValueError(f"{path}: {content} is token {tok.token_to_id(content)}, tokenizer_config.json says {i}")
    return tok


def _with_config_tokens(path: str):
    """A tokenizer.json with the added tokens that only the tokenizer_config.json beside it lists (Qwen3.5's
    audio tokens), as Hugging Face's transformers and the C++ Tokenizer read it, and their {content: id}."""
    config = os.path.join(os.path.dirname(path), "tokenizer_config.json")
    if not os.path.isfile(config):
        return None, {}
    with open(config, encoding="utf-8") as f:
        listed = json.load(f).get("added_tokens_decoder") or {}
    if not listed:
        return None, {}
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    added = spec.get("added_tokens") or []
    names, numbers, new = {a["content"] for a in added}, {a["id"] for a in added}, []
    for i, t in sorted((int(k), v) for k, v in listed.items() if k.isdecimal()):
        if t.get("content") and t["content"] not in names and i not in numbers:
            special = bool(t.get("special", False))
            new.append({"id": i, "content": t["content"], "single_word": bool(t.get("single_word", False)),
                        "lstrip": bool(t.get("lstrip", False)), "rstrip": bool(t.get("rstrip", False)),
                        "normalized": bool(t.get("normalized", not special)), "special": special})
            names.add(t["content"])
            numbers.add(i)
    spec["added_tokens"] = sorted(added + new, key=lambda a: a["id"])  # (the library counts up in this order)
    return spec, {t["content"]: t["id"] for t in new}
