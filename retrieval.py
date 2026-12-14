"""纯标准库 RAG 检索：中文字符 unigram/bigram + ASCII 词的 BM25。

不联网、不依赖向量库。索引构建在内存，语料就是磁盘上的政策条款块。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from policy import Policy

ASCII_RE = re.compile(r"[A-Za-z0-9]+")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
K1 = 1.5
B = 0.75


def tokenize(text: str) -> list:
    """中文按单字 + 相邻双字切，英文数字按词切（含条款号 CL-01 -> CL / 01）。"""
    tokens = [t.lower() for t in ASCII_RE.findall(text)]
    for run in CJK_RUN_RE.findall(text):
        tokens.extend(run)  # 单字，保证短查询也能命中
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


@dataclass(frozen=True)
class Hit:
    clause_id: str
    score: float
    rank: int


class BM25Index:
    def __init__(self, policy: Policy, k1: float = K1, b: float = B):
        self.policy = policy
        self.k1 = k1
        self.b = b
        self.ids = policy.clause_ids()
        self.docs = [tokenize(policy.clauses[cid].text) for cid in self.ids]
        self.lengths = [len(d) for d in self.docs]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        self.tfs = [Counter(d) for d in self.docs]
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 3) -> list:
        qtf = Counter(tokenize(query))
        scored = []
        for i, cid in enumerate(self.ids):
            tf, dl = self.tfs[i], self.lengths[i]
            denom_norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score = 0.0
            for term, qf in qtf.items():
                f = tf.get(term, 0)
                if f == 0 or term not in self.idf:
                    continue
                score += self.idf[term] * (f * (self.k1 + 1)) / (f + denom_norm) * qf
            if score > 0:
                scored.append((score, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [Hit(cid, round(score, 4), r + 1) for r, (score, cid) in enumerate(scored[:k])]


def build_query(order_public: dict) -> str:
    """查询串由请求本身的自然语言 + 结构化字段拼成，不使用任何标注字段。"""
    bits = [order_public["customer_text"], order_public["reason"],
            order_public["category"], order_public["logistics_status"]]
    if order_public["is_vip"]:
        bits.append("VIP会员")
    if order_public["opened"]:
        bits.append("已拆封")
    else:
        bits.append("未拆封")
    if order_public["has_evidence"]:
        bits.append("有质检证据")
    return " ".join(bits)


def detect_conflict(hits: list, policy: Policy):
    """同冲突组、结论不一致的两条同时进 top-k，且其中一条是检索第一名才判冲突。

    "第一名属于该冲突组"是为了避免把偶尔召回的矛盾条款噪声误判成冲突：
    只有矛盾条款真正主导这个请求时，才承认冲突并转人工。
    """
    if not hits:
        return None
    by_group = {}
    for h in hits:
        g = policy.clauses[h.clause_id].conflict_group
        if g and g != "-":
            by_group.setdefault(g, []).append(h.clause_id)
    top = hits[0].clause_id
    for g in sorted(by_group):
        ids = by_group[g]
        if len(ids) >= 2 and top in ids:
            conclusions = {policy.clauses[c].conclusion for c in ids}
            if len(conclusions) >= 2:
                return tuple(sorted(ids)[:2])
    return None
