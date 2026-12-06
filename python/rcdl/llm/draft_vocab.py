# SPDX-License-Identifier: Apache-2.0
"""The vocabulary subset a model's speculative draft predicts from.

    python -m rcdl.llm.draft_vocab MODEL_DIR [--size 65536] [--text FILE ...] [--replies 2]

Speculative decoding drafts each next token with the model's multi-token-prediction layer, and
the draft's logits are the costliest part of it: the whole vocabulary head (248320 rows for
Qwen3.5) is read for every draft. Drafting from the tokens that actually come up reads a
fraction of it. The draft never changes the output (the model itself checks every drafted
token); a token outside the subset is simply never drafted, so a smaller subset drafts right
less often.

The subset: the tokens of the model's own replies to a set of built-in prompts (and of any
--text files), most frequent first, then the lowest ids until --size. Written as
draft_vocab.txt into the model directory and named in its model.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

PROMPTS = [
    "你好！今天心情不太好，能陪我聊聊天吗？",
    "解释一下什么是光合作用，用小学生能听懂的话。",
    "写一首关于秋天的五言绝句。",
    "帮我写一封请假邮件，理由是孩子发烧需要去医院。",
    "推荐几本适合初学者的编程入门书，并说明理由。",
    "如何在家里做一碗好吃的番茄鸡蛋面？",
    "比较一下高铁和飞机出行的优缺点。",
    "什么是人工智能？它对未来的工作会有什么影响？",
    "用 Python 写一个读取 CSV 文件并统计每列平均值的脚本。",
    "给我讲一个关于勇气的小故事。",
    "一个水池有两个进水管，甲管单独注满要 6 小时，乙管要 3 小时，两管一起开多久能注满？",
    "介绍一下中国四大发明及其意义。",
    "怎样才能养成早睡早起的习惯？给出具体可行的建议。",
    "请把这句话翻译成英文：学而不思则罔，思而不学则殆。",
    "简要总结一下第二次世界大战的起因和结果。",
    "我想学习做饭，应该从哪些简单的菜开始？",
    "解释一下区块链的基本原理。",
    "写一段产品介绍：一款可以自动浇花的智能花盆。",
    "如何向老板提出加薪？请给出沟通技巧。",
    "用 C++ 实现一个简单的单例模式，并解释线程安全的问题。",
    "Hi! Can you help me plan a three-day trip to Kyoto?",
    "Explain how a refrigerator works in simple terms.",
    "Write a limerick about a cat who loves to code.",
    "What are the main differences between TCP and UDP?",
    "Summarize the plot of Romeo and Juliet in a few sentences.",
    "Write a polite email declining a meeting invitation.",
    "How do vaccines train the immune system?",
    "Give me five tips for writing clean, maintainable code.",
    "Write a JavaScript function that debounces another function, with a short explanation.",
    "A train travels 300 km in 2.5 hours. What is its average speed, and how long would 450 km take?",
    "What causes the seasons on Earth?",
    "Describe the water cycle step by step.",
    "Write a short motivational message for someone starting a new job.",
    "Translate into Chinese: The early bird catches the worm, but the second mouse gets the cheese.",
    "What is the difference between a list and a tuple in Python?",
    "Explain the concept of supply and demand with an everyday example.",
    "Write a SQL query that finds the top three customers by total order value.",
    "How can I improve my sleep quality?",
    "Tell me a fun fact about octopuses and explain why it is surprising.",
    "Write a haiku about the ocean at night.",
    "Explain recursion to a ten-year-old.",
    "What should I consider when buying a used car?",
    "请用 Markdown 表格列出太阳系八大行星的名称、直径和公转周期。",
    "Write a bash one-liner that counts the lines in all .py files under a directory, and explain it.",
    "介绍一下 RK3588 这类嵌入式芯片常见的应用场景。",
    "If a shirt costs $25 after a 20% discount, what was the original price? Show your work.",
    "用三句话说明为什么要保护生物多样性。",
    "Write the opening paragraph of a mystery novel set in a mountain village.",
    "请详细介绍一下黄山的自然风光和最佳游览季节。",
    "写一篇三百字左右的短文，主题是“我的家乡”。",
    "解释一下通货膨胀的原因，以及它对普通人生活的影响。",
    "怎样科学地减肥？请从饮食和运动两方面说明。",
    "唐朝为什么被认为是中国古代的鼎盛时期？",
    "帮我把下面的会议纪要整理成要点：项目延期两周，测试人员不足，下周一再开会讨论预算。",
    "用通俗的语言解释一下相对论的基本思想。",
    "给一位刚上大学的新生写几条建议。",
    "请写一个关于友谊的童话故事，主人公是一只小狐狸和一只刺猬。",
    "手机电池为什么会越用越不耐用？怎样延长寿命？",
    "介绍几道有代表性的川菜，并说说它们的特点。",
    "请分析一下远程办公的利与弊。",
    "一个长方形的长是宽的 3 倍，周长是 48 厘米，求它的面积。请列式计算。",
    "用 Java 写一个快速排序，并说明它的时间复杂度。",
    "请为一家咖啡店写一段开业宣传文案。",
    "什么是碳中和？中国在这方面有哪些举措？",
    "如果明天要做一次十分钟的演讲，应该怎样准备？",
    "春节有哪些传统习俗？它们分别有什么寓意？",
    "解释一下什么是机器学习中的过拟合，以及如何避免。",
    "请写一首现代诗，描写城市夜晚的灯光。",
]


def build(model_dir: str, size: int = 65536, texts=(), replies: int = 3, max_new_tokens: int = 160) -> list:
    from . import load
    m = load(model_dir, max_context=1024, speculative=False)
    counts: Counter = Counter()
    for path in texts:
        with open(path, encoding="utf-8") as f:
            counts.update(m.encode(f.read()))
    for i, p in enumerate(PROMPTS):
        msgs = [{"role": "user", "content": p}]
        counts.update(m.encode(m.chat_prompt(msgs)))
        for r in range(replies):
            reply = list(m.generate_ids(m.encode(m.chat_prompt(msgs)), max_new_tokens=max_new_tokens,
                                        temperature=0.0 if r == 0 else 0.9, top_p=0.95, seed=r))
            counts.update(reply)
        print(f"\r  {i + 1}/{len(PROMPTS)} prompts, {len(counts)} distinct tokens", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    manifest = json.load(open(os.path.join(model_dir, "model.json")))
    vocab = manifest["config"]["vocab"]
    chosen = [t for t, _ in counts.most_common() if 0 <= t < vocab][:size]
    chosen += [int(i) for i in manifest["tokenizer"]["special"].values()]
    seen = set(chosen)
    for i in range(vocab):  # then the lowest ids (the tokenizer's earliest merges)
        if len(seen) >= size:
            break
        if i not in seen:
            seen.add(i)
    ids = sorted(seen)
    ids = ids[: len(ids) // 32 * 32]  # (the NPU head computes 32 at a time)
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir")
    ap.add_argument("--size", type=int, default=65536)
    ap.add_argument("--text", nargs="*", default=[], help="text files whose tokens count too")
    ap.add_argument("--replies", type=int, default=3, help="replies per built-in prompt (greedy, then sampled)")
    a = ap.parse_args(argv)
    ids = build(a.model_dir, a.size, a.text, a.replies)
    with open(os.path.join(a.model_dir, "draft_vocab.txt"), "w") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    path = os.path.join(a.model_dir, "model.json")
    manifest = json.load(open(path))
    manifest["draft_vocab"] = {"file": "draft_vocab.txt", "size": len(ids)}
    from .convert import sha256
    manifest.setdefault("files", {})["draft_vocab.txt"] = sha256(os.path.join(a.model_dir, "draft_vocab.txt"))
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(f"{a.model_dir}: draft vocabulary of {len(ids)} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
