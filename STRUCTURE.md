# Structure — refund-policy-agent

Policy-grounded refund decision agent. Four-way output with mandatory clause citation; the tool registry deliberately has no refund-execution tool.

## Module map
| File | Role | Key symbols |
|---|---|---|
| `policy/policy_v1.0.md`, `v1.1.md` | Source of truth: clauses with IDs, not prompts | — |
| `policy.py` | Parse/version policies, detect contradictions | `Clause`, `Policy`, `parse_policy_text`, `load_policy`, `conflict_pairs`, `DECISIONS` |
| `retrieval.py` | BM25 over clause text; conflict detection | `tokenize`, `BM25Index`, `build_query`, `detect_conflict` |
| `agent.py` | Tool allowlist, decision schema, validation, audit | `ToolRegistry`, `Decision`, `validate_decision`, `ModelStub`, `AuditLog`, `rule_match`, `Agent`, `BUDGET_MS` |
| `samples.py` | 50 labelled orders: rule / conflict / model / hallucination | `generate`, `RULE_SPECS`, `CONFLICT_SPECS`, `MODEL_SPECS`, `BAD_CITATIONS` |
| `eval.py` | Metrics from labelled samples | `evaluate`, `write_metrics` |
| `run.py` | Orchestrator | `main` |

## Execution flow (`python run.py`)
```
policy.load_policy(v1.0/v1.1) + samples.generate (50)
  -> retrieval.build_query -> BM25Index.search
  -> agent.rule_match (70% short-circuit, budget 3s)
  -> agent.ModelStub only on the remainder
  -> agent.validate_decision   # citation must resolve, else downgrade
  -> agent.AuditLog.append (append-only jsonl)
  -> eval.evaluate -> results/metrics.json
```

## Data flow
policy docs -> parsed clauses -> BM25 hits -> decision (one of 4) + clause_ids + rationale -> validation -> audit log.

## Engineering invariants
- `ToolRegistry` contains exactly 3 tools (query order / logistics / compute amount). No execution tool, by construction.
- Every decision resolves to exactly one of: 退 / 部分退 / 不退 / 转人工.
- Unresolvable citation => hallucination => forced escalation.
- Contradictory clauses => emit both clause IDs and escalate; the model never self-selects.
- Money in integer basis points / minor units; no float.
