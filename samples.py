"""固定 seed 的合成样本生成器 + LLM 录制回放磁带（cassette）。

50 条标注样本：27 条规则可判、8 条冲突政策（4 组互相矛盾的条款对）、15 条需模型判定，
其中 5 条故意录了引用错误的"幻觉"回答，用于验证引用校验降级。
agent 只能看到 public_dict()，gold_* 字段只供评测使用。
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from policy import load_policy

SEED = 20261214
N_SAMPLES = 50


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_text: str
    amount_cents: int
    days_since_delivery: int
    category: str
    reason: str
    logistics_status: str
    is_vip: bool
    opened: bool
    has_evidence: bool
    price_diff_cents: int
    # ↓ 以下字段仅生成器 / 评测可见
    scenario: str
    gold_decision: str
    gold_clauses: tuple
    conflict_group: str
    is_conflict: bool
    is_hallucination: bool

    def public_dict(self) -> dict:
        return {
            "order_id": self.order_id,
            "customer_text": self.customer_text,
            "amount_cents": self.amount_cents,
            "days_since_delivery": self.days_since_delivery,
            "category": self.category,
            "reason": self.reason,
            "logistics_status": self.logistics_status,
            "is_vip": self.is_vip,
            "opened": self.opened,
            "has_evidence": self.has_evidence,
            "price_diff_cents": self.price_diff_cents,
        }

    def to_record(self) -> dict:
        d = asdict(self)
        d["gold_clauses"] = list(self.gold_clauses)
        return d


# 27 条规则样本：clause 决定"适用哪条"，结论从政策文档读取
RULE_SPECS = [
    ("lost", 3, "CL-06", "物流显示丢件 未送达 要求全额退款",
     dict(reason="lost", category="general", logistics_status="lost", days=(0, 3))),
    ("wrong_item", 3, "CL-07", "商家错发漏发 商品与订单不符 要求全额退款",
     dict(reason="wrong_item", category="general", logistics_status="delivered", days=(1, 6))),
    ("digital", 3, "CL-03", "数字商品 虚拟卡密 特殊品类 已交付不支持退款",
     dict(reason="no_reason", category="digital", logistics_status="delivered", days=(1, 6))),
    ("fresh", 3, "CL-03", "生鲜 冷链 特殊品类 不支持退款",
     dict(reason="no_reason", category="fresh", logistics_status="delivered", days=(1, 4))),
    ("custom", 2, "CL-03", "定制商品 刻字 特殊品类 不支持退款",
     dict(reason="no_reason", category="custom", logistics_status="delivered", days=(1, 9))),
    ("beyond_window", 3, "CL-05", "签收已超过最长处理窗口 超期 质量缺陷申诉 窗口期外",
     dict(reason="defect", category="general", logistics_status="delivered", days=(40, 60))),
    ("manual_damage", 3, "CL-08", "已使用 人为损坏 进水 摔坏 要求退款",
     dict(reason="manual_damage", category="general", logistics_status="delivered", days=(2, 12))),
    ("no_reason_clean", 3, "CL-01", "七天无理由退货 签收3天 未拆封 普通商品",
     dict(reason="no_reason", category="general", logistics_status="delivered", days=(1, 7))),
    ("no_reason_opened", 2, "CL-02", "七天无理由 已拆封 功能完好 普通商品 折旧",
     dict(reason="no_reason", category="general", logistics_status="delivered", days=(1, 7), opened=True)),
    ("vip_clean", 2, "CL-10", "VIP会员 延长无理由 未拆封 普通商品 会员等级",
     dict(reason="no_reason", category="general", logistics_status="delivered", days=(10, 25), is_vip=True)),
]

# 8 条冲突样本：4 个冲突组 × 2，每组对应政策文档里两条结论相反的条款
CONFLICT_SPECS = [
    ("G1", 2, "VIP客户 生鲜商品 签收3日 无理由退货 会员等级 全额退款争议", dict(is_vip=True)),
    ("G2", 2, "大促价保 大促商品 价保差价 补退差价 全额 不参与价保", dict()),
    ("G3", 2, "跨境商品 拆封 功能完好 全额退款 一律不退", dict(opened=True)),
    ("G4", 2, "延保 质量缺陷 超窗口期 全额退款 不退 超期", dict(has_evidence=True)),
]

# 15 条模型样本
MODEL_SPECS = [
    ("defect_model", 4, "CL-04", "签收12天 质量缺陷 有质检证据 拆封 功能异常 申请部分退款",
     dict(reason="defect", days=(9, 20), opened=True, has_evidence=True)),
    ("price_drop_model", 3, "CL-09", "价保差价 降价 补差价 申请退差价 部分退",
     dict(reason="price_drop", days=(2, 7), price_diff=(500, 8000))),
    ("evidence_missing_model", 3, "CL-11", "证据缺失 有争议 无法核实签收 需人工核实",
     dict(reason="evidence_missing", days=(2, 12), has_evidence=False)),
    ("opened_late_model", 3, "CL-02", "七天无理由 已拆封 功能完好 签收10天 普通商品 折旧",
     dict(reason="no_reason", days=(8, 14), opened=True)),
    ("vip_opened_model", 2, "CL-02", "VIP会员 已拆封 功能完好 延长无理由 签收15天 折旧",
     dict(reason="no_reason", days=(12, 20), is_vip=True, opened=True)),
]

# 5 条幻觉样本在 15 条模型样本中的位置（0-based），前 3 条录不存在的条款，后 2 条录结论不符的真实条款
HALLUCINATION_POSITIONS = {0, 4, 7, 10, 13}
BAD_CITATIONS = {0: ["CL-99"], 4: ["CL-99"], 7: ["CL-99"], 10: ["CL-01"], 13: ["CL-01"]}
# 2 条"引用自洽但判定错"的模型理解错误：引用校验拦不住，用于让混淆矩阵真实非对角
MISUNDERSTANDINGS = {
    9: {"decision": "部分退", "clause_ids": ["CL-04"]},
    12: {"decision": "退", "clause_ids": ["CL-01"]},
}


def _base_fields(spec: dict, rnd: random.Random) -> dict:
    lo, hi = spec.get("days", (1, 15))
    fields = dict(
        amount_cents=rnd.randint(9900, 199900),
        days_since_delivery=rnd.randint(lo, hi),
        category=spec.get("category", "general"),
        reason=spec.get("reason", "no_reason"),
        logistics_status=spec.get("logistics_status", "delivered"),
        is_vip=spec.get("is_vip", False),
        opened=spec.get("opened", False),
        has_evidence=spec.get("has_evidence", True),
        price_diff_cents=0,
    )
    if "price_diff" in spec:
        lo2, hi2 = spec["price_diff"]
        fields["price_diff_cents"] = rnd.randint(lo2, hi2)
    return fields


def generate():
    """返回 (orders, cassette, summary)。完全确定性。"""
    rnd = random.Random(SEED)
    policy = load_policy("v1.0")
    pairs = {}
    for cid, c in policy.clauses.items():
        g = c.conflict_group
        if g != "-":
            pairs.setdefault(g, []).append(cid)
    orders = []
    cassette = {}
    idx = 0
    retry = 0

    def new_order(scenario, clause_id, text, fields, *, conflict_group="-",
                  is_conflict=False, hallucination=False, gold_override=None, gold_clauses=None):
        nonlocal idx
        idx += 1
        oid = f"R{idx:03d}"
        gold = gold_override or policy.clauses[clause_id].conclusion
        return Order(order_id=oid, customer_text=text, scenario=scenario,
                     gold_decision=gold,
                     gold_clauses=tuple(gold_clauses if gold_clauses is not None else [clause_id]),
                     conflict_group=conflict_group, is_conflict=is_conflict,
                     is_hallucination=hallucination, **fields)

    for key, n, clause, text, spec in RULE_SPECS:
        for _ in range(n):
            orders.append(new_order(key, clause, text, _base_fields(spec, rnd)))
    for group, n, text, spec in CONFLICT_SPECS:
        ids = sorted(pairs[group])[:2]
        for _ in range(n):
            orders.append(new_order("conflict_" + group, ids[0], text,
                                    _base_fields(dict(spec, reason="conflict"), rnd),
                                    conflict_group=group, is_conflict=True,
                                    gold_override="转人工", gold_clauses=ids))
    model_pos = 0
    for key, n, clause, text, spec in MODEL_SPECS:
        for _ in range(n):
            fields = _base_fields(spec, rnd)
            hallucination = model_pos in HALLUCINATION_POSITIONS
            gold = "转人工" if hallucination else policy.clauses[clause].conclusion
            o = new_order(key, clause, text, fields, hallucination=hallucination,
                          gold_override=gold,
                          gold_clauses=[] if hallucination else [clause])
            orders.append(o)
            if hallucination:
                reply = {"decision": policy.clauses[clause].conclusion,
                         "clause_ids": BAD_CITATIONS[model_pos],
                         "reason": "客服话术库中的历史回答（引用未核对）。"}
            elif model_pos in MISUNDERSTANDINGS:
                reply = {"decision": MISUNDERSTANDINGS[model_pos]["decision"],
                         "clause_ids": MISUNDERSTANDINGS[model_pos]["clause_ids"],
                         "reason": "录制的历史误判：引用条款真实存在且结论自洽，但适用条件理解错。"}
            else:
                reply = {"decision": policy.clauses[clause].conclusion,
                         "clause_ids": [clause],
                         "reason": "根据检索到的政策条款，建议按该条款结论处理。"}
            cassette[o.order_id] = {
                "recorded_from": "offline-deterministic-replay-v1",
                "request_id": o.order_id,
                "input_digest": hashlib.sha256(
                    json.dumps(o.public_dict(), ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()[:16],
                "response": reply,
            }
            model_pos += 1

    assert len(orders) == N_SAMPLES, len(orders)
    assert sum(o.is_conflict for o in orders) == 8
    assert sum(o.is_hallucination for o in orders) == 5
    assert len(cassette) == 15
    retry += 0  # 显式声明：生成过程无需重试，seed 固定
    summary = {
        "seed": SEED,
        "n_samples": len(orders),
        "n_rule_samples": sum(1 for o in orders
                              if not o.is_conflict and not o.is_hallucination
                              and o.scenario in {s[0] for s in RULE_SPECS}),
        "n_conflict_samples": sum(o.is_conflict for o in orders),
        "n_model_samples": len(cassette),
        "n_hallucination_samples": sum(o.is_hallucination for o in orders),
        "n_misunderstanding_samples": len(MISUNDERSTANDINGS),
        "conflict_pairs": {g: sorted(v)[:2] for g, v in pairs.items()},
        "policy_version_for_gold": policy.version,
    }
    return orders, cassette, summary


def write_artifacts(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    orders, cassette, summary = generate()
    (outdir / "samples.json").write_text(
        json.dumps({"summary": summary, "samples": [o.to_record() for o in orders]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (outdir / "cassette.json").write_text(
        json.dumps(cassette, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return orders, cassette, summary
