"""退款政策判定 agent：确定性规则过滤 + 离线录制回放 stub + 引用校验降级。

权限边界：工具注册表里只有三个只读/纯计算工具，没有任何执行退款的工具。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path

from policy import DECISIONS, Policy
from retrieval import BM25Index, build_query, detect_conflict

BUDGET_MS = 3000
FORBIDDEN_TOOL_PATTERNS = (
    "execute_refund", "issue_refund", "do_refund", "refund_order", "refund_money",
    "直接退款", "执行退款", "approve_refund", "支付", "pay_out",
)


# ---------------------------------------------------------------- 工具注册表
class ToolRegistry:
    """只有 3 个工具：查订单、查物流、算退款金额。没有"直接退款"。"""

    def __init__(self, public_orders: list):
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("""CREATE TABLE orders (
            order_id TEXT PRIMARY KEY, amount_cents INTEGER, days_since_delivery INTEGER,
            category TEXT, reason TEXT, is_vip INTEGER, opened INTEGER,
            has_evidence INTEGER, price_diff_cents INTEGER)""")
        self.conn.execute("""CREATE TABLE logistics (
            order_id TEXT PRIMARY KEY, status TEXT, days_since_delivery INTEGER)""")
        for o in public_orders:
            self.conn.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?)",
                (o["order_id"], o["amount_cents"], o["days_since_delivery"], o["category"],
                 o["reason"], int(o["is_vip"]), int(o["opened"]), int(o["has_evidence"]),
                 o["price_diff_cents"]))
            self.conn.execute("INSERT INTO logistics VALUES (?,?,?)",
                              (o["order_id"], o["logistics_status"], o["days_since_delivery"]))
        self.conn.commit()
        self.tools = {
            "lookup_order": self.lookup_order,
            "lookup_logistics": self.lookup_logistics,
            "compute_refund_amount_cents": self.compute_refund_amount_cents,
        }
        self.call_log = []

    @property
    def names(self):
        return tuple(self.tools)

    def assert_boundary(self):
        assert len(self.tools) == 3, "工具注册表必须且只能有 3 个工具"
        for name in self.tools:
            assert not any(p in name for p in FORBIDDEN_TOOL_PATTERNS), name
        return True

    def call(self, name: str, **kwargs):
        if name not in self.tools:
            raise PermissionError(f"工具 {name} 未注册；agent 能判，不能执行")
        self.call_log.append(name)
        return self.tools[name](**kwargs)

    def lookup_order(self, order_id: str) -> dict:
        row = self.conn.execute("SELECT * FROM orders WHERE order_id=?", (order_id,)).fetchone()
        return dict(row) if row else {}

    def lookup_logistics(self, order_id: str) -> dict:
        row = self.conn.execute("SELECT * FROM logistics WHERE order_id=?", (order_id,)).fetchone()
        return dict(row) if row else {}

    @staticmethod
    def compute_refund_amount_cents(amount_cents: int, ratio_bp: int,
                                   price_diff_cents: int = 0) -> int:
        """只算钱，不动钱。全部整数分 + 整数基点，无 float。"""
        assert type(amount_cents) is int and type(ratio_bp) is int and type(price_diff_cents) is int
        if amount_cents < 0 or ratio_bp < 0 or price_diff_cents < 0:
            raise ValueError("金额/比例不得为负")
        if ratio_bp == 0 and price_diff_cents > 0:  # 价保差价条款 CL-09
            return min(price_diff_cents, amount_cents)
        return amount_cents * ratio_bp // 10000


# ---------------------------------------------------------------- 输出 schema
@dataclass
class Decision:
    request_id: str
    decision: str                       # 四选一，且只有一个
    clause_ids: tuple                   # 条款号引用
    reason: str
    refund_amount_cents: int            # 整数分
    policy_version: str
    route: str                          # rule / conflict / model
    downgraded: bool
    retrieved: tuple
    tool_calls: tuple
    latency_ms: int
    citation_check: dict = field(default_factory=dict)

    def output(self) -> dict:
        d = asdict(self)
        d["clause_ids"] = list(self.clause_ids)
        d["retrieved"] = list(self.retrieved)
        d["tool_calls"] = list(self.tool_calls)
        return d


def validate_decision(dec: Decision, policy: Policy, retrieved: tuple) -> tuple:
    """引用校验：存在性 / 是否检索到 / 结论是否支持判定。返回 (ok, errors, detail)。"""
    errors = []
    detail = {"exists": [], "in_retrieved": [], "conclusion_consistent": [],
              "rejected": [], "rule": "非转人工必须有引用；转人工可无引用（降级）或恰为冲突两条"}
    if dec.decision not in DECISIONS:
        errors.append("判定不在四选一内")
    if type(dec.refund_amount_cents) is not int or dec.refund_amount_cents < 0:
        errors.append("退款金额必须是非负整数分")
    if dec.decision in ("不退", "转人工") and dec.refund_amount_cents != 0:
        errors.append("不退/转人工的退款金额必须为 0")
    if not dec.reason.strip():
        errors.append("理由为空")
    if len(dec.clause_ids) > 2 and dec.decision == "转人工":
        errors.append("冲突判定最多引用两个条款号")
    conflict_style = dec.decision == "转人工" and len(dec.clause_ids) >= 2
    if dec.decision == "转人工" and len(dec.clause_ids) == 0:
        detail["valid"] = not errors
        return (not errors), errors, detail          # 降级路径：允许零引用
    if dec.decision != "转人工" and len(dec.clause_ids) == 0:
        errors.append("非转人工判定必须引用条款号")
    conclusions = set()
    for cid in dec.clause_ids:
        c = policy.clauses.get(cid)
        if c is None:
            errors.append(f"引用条款 {cid} 不存在于政策 {policy.version}")
            detail["rejected"].append({"clause_id": cid, "why": "不存在"})
            continue
        detail["exists"].append(cid)
        if policy.clauses[cid].clause_id not in retrieved:
            errors.append(f"引用条款 {cid} 不在检索结果中")
            detail["rejected"].append({"clause_id": cid, "why": "未检索到"})
        else:
            detail["in_retrieved"].append(cid)
        if conflict_style:
            # 冲突判定只要求两条条款结论不一致，不要求它们各自等于"转人工"
            detail["conclusion_consistent"].append(cid)
        elif c.conclusion != dec.decision:
            errors.append(f"引用条款 {cid} 结论为 {c.conclusion}，不支持判定 {dec.decision}")
            detail["rejected"].append({"clause_id": cid, "why": "结论不符"})
        else:
            detail["conclusion_consistent"].append(cid)
        conclusions.add(c.conclusion)
    if conflict_style and len(conclusions) < 2:
        errors.append("冲突判定引用的两条条款结论必须不一致")
    detail["valid"] = not errors
    return (not errors), errors, detail


# ---------------------------------------------------------------- 离线模型 stub
class ModelStub:
    """可替换的确定性回放：从 cassette 读取录制回答，未录制则给出无结论回答。"""

    def __init__(self, cassette: dict):
        self.cassette = cassette
        self.calls = 0
        self.unknown_keys = 0

    def complete(self, request_id: str, payload: dict) -> dict:
        self.calls += 1
        rec = self.cassette.get(request_id)
        if rec is None:
            self.unknown_keys += 1
            return {"decision": "转人工", "clause_ids": [],
                    "reason": "回放磁带无此输入，拒绝猜测，转人工"}
        return dict(rec["response"])


# ---------------------------------------------------------------- 追加式审计日志
class AuditLog:
    """append-only：只以 'a' 打开。修正靠追加新记录（rejected_candidate），从不覆盖。"""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = self._next_run_id()
        self.seq = 0

    def _next_run_id(self) -> int:
        if not self.path.exists():
            return 1
        mx = 0
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    mx = max(mx, int(json.loads(line).get("run_id", 0)))
                except json.JSONDecodeError:
                    continue
        return mx + 1

    def append(self, record: dict) -> dict:
        self.seq += 1
        rec = {"run_id": self.run_id, "seq": self.seq, **record}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        return rec

    def records(self, phase: str = "main") -> list:
        out = []
        if not self.path.exists():
            return out
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("run_id") == self.run_id and r.get("phase") == phase:
                    out.append(r)
        return out

    def decisions(self, phase: str = "main") -> list:
        return [r for r in self.records(phase) if r.get("event") == "decision"]


# ---------------------------------------------------------------- 规则过滤
def rule_match(public: dict, policy: Policy):
    """确定性规则：只决定"适用哪一条"；结论与比例一律从政策文档读取。"""
    days = public["days_since_delivery"]
    if public["logistics_status"] in ("lost", "not_delivered"):
        return "CL-06"
    if public["reason"] == "wrong_item":
        return "CL-07"
    if public["category"] in ("digital", "fresh", "custom"):
        return "CL-03"
    if days > policy.cutoff_days("CL-05"):
        return "CL-05"
    if public["reason"] == "manual_damage":
        return "CL-08"
    if public["reason"] == "no_reason":
        if public["is_vip"] and not public["opened"] and days <= 30:
            return "CL-10"
        if days <= 7:
            return "CL-02" if public["opened"] else "CL-01"
    return None


def simulated_latency_ms(order_id: str, version: str, route: str) -> int:
    """确定性模拟耗时：由 (订单号, 版本, 路径) 哈希得到，可复现，不是墙钟时间。"""
    h = int.from_bytes(hashlib.sha256(f"{order_id}|{version}|{route}".encode()).digest()[:4], "big")
    if route == "model":
        return 900 + h % 1500          # 900..2399 ms，预算内
    if route == "conflict":
        return 120 + h % 200
    return 60 + h % 120


@dataclass
class Stats:
    total: int = 0
    rule_filter_hits: int = 0
    conflict_hits: int = 0
    model_calls: int = 0
    degradations: int = 0
    tool_calls: int = 0


class Agent:
    def __init__(self, policy: Policy, index: BM25Index, tools: ToolRegistry,
                 stub: ModelStub, audit: AuditLog, top_k: int = 3):
        self.policy, self.index, self.tools = policy, index, tools
        self.stub, self.audit, self.top_k = stub, audit, top_k
        self.stats = Stats()
        self.tools.assert_boundary()

    def _amount(self, public: dict, clause_id: str) -> int:
        c = self.policy.clauses.get(clause_id)
        if c is None or c.conclusion not in ("退", "部分退"):
            return 0
        return self.tools.call("compute_refund_amount_cents",
                               amount_cents=public["amount_cents"],
                               ratio_bp=c.ratio_bp,
                               price_diff_cents=public["price_diff_cents"])

    def decide(self, public: dict, phase: str = "main") -> Decision:
        self.stats.total += 1
        query = build_query(public)
        hits = self.index.search(query, k=self.top_k)
        retrieved = tuple(h.clause_id for h in hits)
        calls_before = len(self.tools.call_log)
        self.tools.call("lookup_order", order_id=public["order_id"])
        self.tools.call("lookup_logistics", order_id=public["order_id"])
        payload = {"request_id": public["order_id"],
                   "policy_version": self.policy.version,
                   "retrieved": [{"clause_id": h.clause_id, "score": h.score} for h in hits]}
        payload_digest = hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]

        conflict = detect_conflict(hits, self.policy)
        if conflict:
            self.stats.conflict_hits += 1
            self.stats.rule_filter_hits += 1
            candidate = Decision(
                public["order_id"], "转人工", conflict,
                "检索到互相矛盾的两条政策条款，按 CL-12 同时列出两个条款号并转人工，不自行选择",
                0, self.policy.version, "conflict", False, retrieved, (), 0)
        else:
            cid = rule_match(public, self.policy)
            if cid:
                self.stats.rule_filter_hits += 1
                c = self.policy.clauses[cid]
                amount = self._amount(public, cid)
                candidate = Decision(
                    public["order_id"], c.conclusion, (cid,),
                    f"规则过滤命中条款 {cid}（{c.title}），结论与比例取自政策文档 {self.policy.version}",
                    amount, self.policy.version, "rule", False, retrieved, (), 0)
            else:
                self.stats.model_calls += 1
                resp = self.stub.complete(public["order_id"], payload)
                cited = tuple(resp.get("clause_ids", []))
                amount = self._amount(public, cited[0]) if cited else 0
                candidate = Decision(
                    public["order_id"], resp.get("decision", "转人工"), cited,
                    resp.get("reason", ""), amount, self.policy.version, "model", False,
                    retrieved, (), 0)

        ok, errors, check = validate_decision(candidate, self.policy, retrieved)
        tool_calls = tuple(self.tools.call_log[calls_before:])
        self.stats.tool_calls += len(tool_calls)
        latency = simulated_latency_ms(public["order_id"], self.policy.version, candidate.route)
        if not ok:
            # 修正靠追加新记录，不改原候选
            self.audit.append({"event": "rejected_candidate", "phase": phase,
                               "request_id": public["order_id"], "input": public,
                               "candidate": candidate.output(), "errors": errors,
                               "citation_check": check, "note": "引用校验失败，判为幻觉，追加降级记录"})
            self.stats.degradations += 1
            final = Decision(public["order_id"], "转人工", (),
                             "引用校验失败（幻觉/检索未召回/结论不符），降级转人工：" + "; ".join(errors[:3]),
                             0, self.policy.version, candidate.route, True, retrieved,
                             tool_calls, latency)
            _, _, final_check = validate_decision(final, self.policy, retrieved)
            final.citation_check = final_check
            check = final_check   # 审计里的 citation_check 描述的是最终输出
        else:
            final = candidate
            final.tool_calls = tool_calls
            final.latency_ms = latency
            final.citation_check = check
        self.audit.append({
            "event": "decision", "phase": phase,
            "input": public, "query": query,
            "output": final.output(),
            "citation_check": final.citation_check,
            "downgraded": final.downgraded,
            "degrade_errors": errors if not ok else [],
            "retrieved": list(retrieved),
            "tool_calls": list(tool_calls),
            "latency_ms": latency,
            "model_input_digest": payload_digest,
            "policy_version": self.policy.version,
            "budget_ms": BUDGET_MS,
        })
        return final
