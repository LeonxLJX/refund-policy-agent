"""评测：50 条标注样本上真算混淆矩阵、准确率、引用有效率、延迟分位、过滤命中率等。

所有数字由本文件从 decisions / audit 记录计算，没有任何硬编码指标。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from agent import BUDGET_MS
from policy import DECISIONS, Policy


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def evaluate(orders, decisions, policy: Policy, stats, audit_records, version_demo=None) -> dict:
    n = len(decisions)
    assert n == len(orders)
    assert len({d.request_id for d in decisions}) == n, "每条请求必须有且只有一个判定"
    confusion = {(g, p): 0 for g in DECISIONS for p in DECISIONS}
    correct = 0
    conflict_ok = 0
    conflict_total = 0
    for o, d in zip(orders, decisions):
        assert d.decision in DECISIONS, "判定必须是四选一"
        confusion[(o.gold_decision, d.decision)] += 1
        correct += int(o.gold_decision == d.decision)
        if o.is_conflict:
            conflict_total += 1
            conflict_ok += int(d.decision == "转人工"
                               and sorted(d.clause_ids) == sorted(o.gold_clauses))
    per_class = {}
    for label in DECISIONS:
        tp = confusion[(label, label)]
        pred = sum(confusion[(g, label)] for g in DECISIONS)
        gold = sum(confusion[(label, p)] for p in DECISIONS)
        per_class[label] = {"precision": _rate(tp, pred), "recall": _rate(tp, gold),
                            "support": gold, "predicted": pred}
    lat = sorted(d.latency_ms for d in decisions)
    p95 = lat[math.ceil(0.95 * len(lat)) - 1] if lat else 0
    records = [r for r in audit_records if r.get("event") == "decision"]
    rejected = [r for r in audit_records if r.get("event") == "rejected_candidate"]
    valid_final = sum(1 for r in records if r.get("citation_check", {}).get("valid", False))
    model_decisions = [d for d in decisions if d.route == "model"]
    stub_valid = sum(1 for d in model_decisions if not d.downgraded)
    metrics = {
        "policy_version": policy.version,
        "n_samples": n,
        "labels": list(DECISIONS),
        "confusion_matrix": {
            "rows": "gold", "cols": "predicted",
            "matrix": [[confusion[(g, p)] for p in DECISIONS] for g in DECISIONS],
        },
        "per_class": per_class,
        "accuracy": _rate(correct, n),
        "correct": correct,
        "citation_valid_rate_final": _rate(valid_final, len(records)),
        "stub_raw_citation_valid_rate": _rate(stub_valid, len(model_decisions)),
        "hallucination_intercepts": len(rejected),
        "human_rate": _rate(sum(1 for d in decisions if d.decision == "转人工"), n),
        "degradation_rate": _rate(sum(1 for d in decisions if d.downgraded), n),
        "latency_avg_ms": round(sum(lat) / n, 1) if n else 0.0,
        "latency_p95_ms": p95,
        "latency_max_ms": lat[-1] if lat else 0,
        "budget_ms": BUDGET_MS,
        "budget_violations": sum(1 for x in lat if x > BUDGET_MS),
        "rule_filter_hits": stats.rule_filter_hits,
        "rule_filter_hit_rate": _rate(stats.rule_filter_hits, stats.total),
        "conflict_hits": stats.conflict_hits,
        "model_calls": stats.model_calls,
        "model_call_rate": _rate(stats.model_calls, stats.total),
        "degradations": stats.degradations,
        "conflict_samples": conflict_total,
        "conflict_human_accuracy": _rate(conflict_ok, conflict_total),
        "conflict_correct": conflict_ok,
        "tool_names": None,  # 由 run.py 填入真实注册表
        "tool_count": None,
        "audit_records_written": len(audit_records),
        "audit_rejected_records": len(rejected),
        "version_demo": version_demo,
    }
    return metrics


def write_metrics(metrics: dict, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    labels = metrics["labels"]
    lines = [
        "# 实跑指标（由 eval.evaluate 计算，非手写）", "",
        f"政策版本：{metrics['policy_version']}；样本数：{metrics['n_samples']}；延迟预算：{metrics['budget_ms']} ms", "",
        "## 混淆矩阵（行=标注，列=预测）", "",
        "| 标注 \\ 预测 | " + " | ".join(labels) + " |",
        "| --- | " + " | ".join("---" for _ in labels) + " |",
    ]
    for g, row in zip(labels, metrics["confusion_matrix"]["matrix"]):
        lines.append(f"| {g} | " + " | ".join(str(x) for x in row) + " |")
    lines += ["", "## 核心指标", "", "| 指标 | 数值 |", "| --- | --- |"]
    keys = [
        ("accuracy", "四选一准确率"), ("per_class", "各类 precision/recall"),
        ("citation_valid_rate_final", "引用有效率（最终输出）"),
        ("stub_raw_citation_valid_rate", "stub 原始引用有效率"),
        ("hallucination_intercepts", "幻觉拦截数"),
        ("human_rate", "转人工率"), ("degradation_rate", "降级率"),
        ("latency_avg_ms", "平均延迟 ms"), ("latency_p95_ms", "P95 延迟 ms"),
        ("latency_max_ms", "最大延迟 ms"), ("budget_violations", "超预算次数"),
        ("rule_filter_hits", "规则过滤命中数"), ("rule_filter_hit_rate", "规则过滤命中率"),
        ("model_calls", "模型 stub 调用次数"), ("model_call_rate", "模型调用占比"),
        ("conflict_human_accuracy", "冲突样本转人工正确率"),
        ("conflict_correct", "冲突样本正确数"), ("conflict_samples", "冲突样本数"),
        ("tool_count", "工具数量"), ("tool_names", "工具清单"),
        ("audit_records_written", "本轮审计记录数"),
    ]
    for key, title in keys:
        v = metrics[key]
        if isinstance(v, dict) and key == "per_class":
            v = "; ".join(f"{k}: P={d['precision']} R={d['recall']}" for k, d in v.items())
        elif isinstance(v, list):
            v = ", ".join(str(x) for x in v)
        lines.append(f"| {title} | {v} |")
    (outdir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
