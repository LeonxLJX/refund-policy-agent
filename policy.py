"""政策文档加载与解析。

政策是 policy/ 目录里的 markdown 文档，不是 prompt。
每个条款块以 `## CL-xx | 标题` 开头，块内 `- 键: 值` 是可解析的元数据。
agent 只从磁盘加载它，改文档即改判定（结论、比例基点、窗口天数都来自文档）。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent / "policy"
VERSION_FILES = {
    "v1.0": "refund_policy_v1.0.md",
    "v1.1": "refund_policy_v1.1.md",
}
DECISIONS = ("退", "部分退", "不退", "转人工")
BASIS_POINTS = 10000
CLAUSE_RE = re.compile(r"^##\s+(CL-[A-Za-z0-9-]+)\s*\|\s*(.+?)\s*$", re.M)
FIELD_RE = re.compile(r"^-\s*([^:：]+)\s*[:：]\s*(.*?)\s*$", re.M)


@dataclass(frozen=True)
class Clause:
    clause_id: str
    title: str
    fields: dict
    text: str

    @property
    def conclusion(self) -> str:
        return self.fields["结论"]

    @property
    def ratio_bp(self) -> int:
        return int(self.fields.get("比例基点", "0"))

    @property
    def conflict_group(self) -> str:
        return self.fields.get("冲突组", "-")

    @property
    def body(self) -> str:
        return self.fields.get("正文", "")


@dataclass(frozen=True)
class Policy:
    version: str
    path: str
    intro: str
    clauses: dict

    def cutoff_days(self, clause_id: str = "CL-05") -> int:
        return int(self.clauses[clause_id].fields["窗口天数"])

    def clause_ids(self) -> list:
        return list(self.clauses)


def parse_policy_text(text: str, version: str, path: str = "<memory>") -> Policy:
    pieces = re.split(r"(?=^## CL-)", text, flags=re.M)
    intro = pieces[0]
    clauses = {}
    for piece in pieces[1:]:
        m = CLAUSE_RE.match(piece)
        if not m:
            continue
        cid, title = m.group(1), m.group(2)
        fields = {k.strip(): v.strip() for k, v in FIELD_RE.findall(piece)}
        if "结论" not in fields or fields["结论"] not in DECISIONS:
            raise ValueError(f"{path} 条款 {cid} 结论非法或缺失: {fields.get('结论')}")
        if "比例基点" in fields:
            int(fields["比例基点"])
        clauses[cid] = Clause(cid, title, fields, piece.strip())
    declared = re.search(r"^-\s*版本[:：]\s*(\S+)", intro, re.M)
    if declared and declared.group(1) != version:
        raise ValueError(f"{path} 文档声明版本 {declared.group(1)} 与请求 {version} 不一致")
    if not clauses:
        raise ValueError(f"{path} 未解析到任何条款")
    return Policy(version, path, intro.strip(), clauses)


def load_policy(version: str) -> Policy:
    if version not in VERSION_FILES:
        raise KeyError(f"未知政策版本: {version}，可用: {list(VERSION_FILES)}")
    path = POLICY_DIR / VERSION_FILES[version]
    return parse_policy_text(path.read_text(encoding="utf-8"), version, str(path))


def write_policy_manifest(outdir: Path, policies: list) -> dict:
    """把"这次跑用的是哪份文档"落成可核对的清单（含文件 sha256）。"""
    outdir.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in policies:
        raw = Path(p.path).read_bytes()
        entries.append({
            "version": p.version,
            "file": Path(p.path).name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "clause_count": len(p.clauses),
            "clause_ids": p.clause_ids(),
            "conflict_pairs": conflict_pairs(p),
        })
    manifest = {"policy_is": "document, not prompt", "documents": entries}
    (outdir / "policy_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def conflict_pairs(policy: Policy) -> dict:
    """文档里带 `冲突组` 标注的互相矛盾条款对（人工标注，非语义推断）。"""
    groups = {}
    for cid, clause in policy.clauses.items():
        g = clause.conflict_group
        if g and g != "-":
            groups.setdefault(g, []).append(cid)
    return {g: ids for g, ids in groups.items() if len(ids) >= 2}
