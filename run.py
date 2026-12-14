"""一键入口：生成政策样本 -> 跑 agent -> 跑评测 -> 打印真实指标 -> 写 results/。

用法：python run.py
零 pip 依赖、零联网、零 API key；LLM 用离线录制回放 stub；seed 固定，结果可复现。
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from agent import Agent, AuditLog, ModelStub, ToolRegistry
from eval import evaluate, write_metrics
from policy import load_policy, write_policy_manifest
from retrieval import BM25Index
from samples import write_artifacts

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def banner(title: str):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def main():
    banner("P2 退款政策判定 agent · 离线可复现实跑")
    # 1) 生成样本与录制回放磁带
    orders, cassette, summary = write_artifacts(RESULTS)
    print(f"[1] 生成样本 seed={summary['seed']} 共 {summary['n_samples']} 条："
          f"规则 {summary['n_rule_samples']} / 冲突 {summary['n_conflict_samples']} / "
          f"需模型 {summary['n_model_samples']} / 幻觉样本 {summary['n_hallucination_samples']}")
    print(f"    冲突条款对：{summary['conflict_pairs']}")

    # 2) 政策是文档不是 prompt：从 policy/ 加载
    pol10 = load_policy("v1.0")
    pol11 = load_policy("v1.1")
    print(f"[2] 加载政策文档 v1.0({len(pol10.clauses)} 条) / v1.1({len(pol11.clauses)} 条)，"
          f"v1.0 最长窗口 {pol10.cutoff_days()} 天，v1.1 {pol11.cutoff_days()} 天")

    demo_public = None
    for o in orders:
        if o.scenario == "vip_clean":
            demo_public = o.public_dict()
            break
    assert demo_public is not None
    demo_public = dict(demo_public, order_id="DEMO-VIP-01")

    publics = [o.public_dict() for o in orders] + [demo_public]
    tools = ToolRegistry(publics)
    assert tools.assert_boundary()
    print(f"[3] 工具注册表（{len(tools.names)} 个）：{', '.join(tools.names)}")
    print("    权限边界：注册表里没有 execute_refund / 直接退款；agent 能判，不能执行")

    audit = AuditLog(RESULTS / "audit.jsonl")
    stub = ModelStub(cassette)
    agent = Agent(pol10, BM25Index(pol10), tools, stub, audit)

    banner("[4] 跑 50 条标注样本")
    decisions = [agent.decide(o.public_dict(), phase="main") for o in orders]
    for o, d in list(zip(orders, decisions))[:6]:
        print(f"  {o.order_id} {o.gold_decision:4s} -> {d.decision:4s} "
              f"引用={','.join(d.clause_ids) or '-':<14s} 金额={d.refund_amount_cents}分 "
              f"路径={d.route:<8s} 降级={d.downgraded}")

    # 5) 两版本演示：同一订单，只换文档
    banner("[5] 版本演示（同一订单，只换政策文档）")
    demo_results = []
    for pol in (pol10, pol11):
        a = Agent(pol, BM25Index(pol), tools, stub, audit)
        d = a.decide(demo_public, phase="version_demo")
        clause = pol.clauses["CL-10"]
        demo_results.append({"version": pol.version, "decision": d.decision,
                             "clause_ids": list(d.clause_ids),
                             "refund_amount_cents": d.refund_amount_cents,
                             "cl10_conclusion": clause.conclusion,
                             "cl10_ratio_bp": clause.ratio_bp})
        print(f"  {pol.version} CL-10 结论={clause.conclusion} 比例={clause.ratio_bp}bp "
              f"=> 判定 {d.decision}，引用 {','.join(d.clause_ids)}，金额 {d.refund_amount_cents} 分")
    changed = demo_results[0]["decision"] != demo_results[1]["decision"]
    print(f"  文档更新是否改变判定：{changed}（未改任何代码）")

    # 6) 评测
    records = audit.records("main")
    metrics = evaluate(orders, decisions, pol10, agent.stats, records,
                       version_demo={"changed": changed, "results": demo_results,
                                     "order_id": demo_public["order_id"]})
    metrics["tool_names"] = list(tools.names)
    metrics["tool_count"] = len(tools.names)
    metrics["cassette_entries"] = len(cassette)
    metrics["seed"] = summary["seed"]
    write_metrics(metrics, RESULTS)

    banner("[6] 实跑指标（全部由 eval.evaluate 计算）")
    labels = metrics["labels"]
    print("混淆矩阵：行=标注，列=预测")
    print("        " + " ".join(f"{x:>6s}" for x in labels))
    for g, row in zip(labels, metrics["confusion_matrix"]["matrix"]):
        print(f"  {g:<5s} " + " ".join(f"{x:>6d}" for x in row))
    print()
    for key, title in [
        ("accuracy", "四选一准确率"),
        ("citation_valid_rate_final", "引用有效率（最终输出）"),
        ("stub_raw_citation_valid_rate", "stub 原始引用有效率"),
        ("hallucination_intercepts", "幻觉拦截数"),
        ("human_rate", "转人工率"),
        ("latency_avg_ms", "平均延迟 ms"),
        ("latency_p95_ms", "P95 延迟 ms"),
        ("budget_violations", "超预算次数"),
        ("rule_filter_hits", "规则过滤命中数"),
        ("rule_filter_hit_rate", "规则过滤命中率"),
        ("model_calls", "模型 stub 调用次数"),
        ("model_call_rate", "模型调用占比"),
        ("conflict_human_accuracy", "冲突样本转人工正确率"),
        ("degradations", "降级次数"),
    ]:
        print(f"  {title:<24s} {metrics[key]}")
    print(f"\n  延迟预算 {metrics['budget_ms']} ms；工具数 {metrics['tool_count']}；"
          f"本轮审计记录 {metrics['audit_records_written']} 条（append-only）")
    print(f"\n结果文件：results/metrics.json, results/metrics.md, results/audit.jsonl, "
          f"results/samples.json, results/cassette.json")
    print("完成。")
    return metrics


if __name__ == "__main__":
    main()
