# Chat templates (test fixtures)

The original Hugging Face chat templates that `tests/test_llm_chatfmt.py` renders with jinja2
as the reference for `rcdl.llm._chatfmt`. Each file is the `chat_template` of the model repo
below, unmodified (Apache-2.0, from Qwen).

| file | source repo |
|---|---|
| `qwen3.5.jinja` | `Qwen/Qwen3.5-0.8B` (`tokenizer_config.json`) |

A template updated upstream is a reason to re-check, not to edit these copies.
