"""Benchmark 0-retry vs. 1-retry guarded text-to-SQL self-repair on Bench-Hard.

Runs ``run_text2sql_pipeline(..., max_retries=1, max_rows=100, timeout_s=0.5,
enforce_schema_tables=True)`` in a single pass across ``data/test_hard.jsonl`` (n=200)
using ``MLXBackend`` (``Qwen3.5-2B-OptiQ-4bit`` + ``adapters-v5-2b``) and compares
Attempt 0 (0-retry baseline) against Final (1-retry self-repair) using the gold
execution & result-matching logic from ``scripts/eval_sqlite.py``.

Usage:
  uv run python scripts/eval_repair.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS_DIR))

import eval_sqlite as es  # noqa: E402
from app.model_backend import (  # noqa: E402
    DEFAULT_ADAPTER_PATH,
    DEFAULT_MODEL_ID,
    MLXBackend,
)
from app.repair import run_text2sql_pipeline  # noqa: E402

DEFAULT_TEST_DATA = ROOT / "data" / "test_hard.jsonl"
DEFAULT_OUTPUT = ROOT / "results" / "eval_repair_v5_hard.json"
COMPLEXITIES = ("aggregation", "subqueries", "multiple_joins", "window functions")


def pct_str(num: int, den: int) -> str:
    return f"{(num / den * 100):.1f}%" if den else "n/a"


def pct_val(num: int, den: int) -> float:
    return round(num / den * 100.0, 2) if den else 0.0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
    return round(ordered[idx], 2)


def results_match(
    pred_rows_raw: list[list],
    gold_rows: list[tuple],
    gold_sql: str,
) -> bool:
    pred_rows = es.normalize_rows([tuple(r) for r in pred_rows_raw])
    order_sensitive = "order by" in es.normalize_sql(gold_sql)
    if order_sensitive:
        return pred_rows == gold_rows
    return Counter(pred_rows) == Counter(gold_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark 0-retry vs 1-retry text-to-SQL repair on Bench-Hard."
    )
    parser.add_argument("--test-data", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-path", type=str, default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--num-samples", type=int, default=0, help="0 = all rows")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.test_data.read_text().splitlines() if line.strip()]
    if args.num_samples > 0:
        rows = rows[: args.num_samples]

    adapter = args.adapter_path.strip() if args.adapter_path else None
    print(f"Loading MLXBackend(model_id={args.model_id!r}, adapter_path={adapter!r})...", flush=True)
    backend = MLXBackend(model_id=args.model_id, adapter_path=adapter, max_tokens=200)

    total = len(rows)
    zero_retry_runs = 0
    zero_retry_matches = 0
    zero_retry_blocks = 0
    one_retry_runs = 0
    one_retry_matches = 0
    one_retry_blocks = 0
    retries_triggered = 0
    retries_fixed_exec = 0
    retries_fixed_match = 0

    a0_latencies: list[float] = []
    final_latencies: list[float] = []

    by_complexity: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "a0_runs": 0,
            "a0_match": 0,
            "final_runs": 0,
            "final_match": 0,
            "retries_triggered": 0,
            "retries_fixed_exec": 0,
            "retries_fixed_match": 0,
        }
    )

    repair_success_examples: list[dict] = []
    repair_failure_examples: list[dict] = []
    per_row_records: list[dict] = []

    for i, row in enumerate(rows):
        prompt, gold_sql = es.split_text_example(row["text"])
        schema_ddl = es.extract_sql_context(prompt)
        question = prompt.split("\nQ: ", 1)[1].strip()
        complexity = row.get("sql_complexity", "unknown")

        conn = es.setup_db(schema_ddl)
        if conn is None:
            raise RuntimeError(f"Unexpected DDL setup error at Bench-Hard row {i}")
        try:
            ok_gold, gold_res = es.run_query_with_timeout(conn, gold_sql)
            if not ok_gold:
                raise RuntimeError(f"Unexpected gold SQL error at row {i}: {gold_res}")
        finally:
            conn.close()

        result = run_text2sql_pipeline(
            schema_ddl=schema_ddl,
            question=question,
            generate_fn=backend.generate,
            max_retries=1,
            max_rows=100,
            timeout_s=0.5,
            enforce_schema_tables=True,
        )

        a0 = result.trace[0]
        a0_blocked = not a0.guardrail_allowed
        a0_ran = a0.executed
        a0_match = bool(
            a0_ran and result.attempts == 1 and results_match(result.rows, gold_res, gold_sql)
        )
        a0_lat_ms = round(a0.generation_ms + a0.execution_ms, 3)

        final_blocked = result.blocked_reason is not None
        final_ran = result.executed
        final_match = bool(final_ran and results_match(result.rows, gold_res, gold_sql))
        final_lat_ms = round(result.total_ms, 3)

        retry_triggered = result.attempts > 1
        retry_fixed_exec = (not a0_ran) and final_ran
        retry_fixed_match = (not a0_match) and final_match

        zero_retry_runs += int(a0_ran)
        zero_retry_matches += int(a0_match)
        zero_retry_blocks += int(a0_blocked)
        one_retry_runs += int(final_ran)
        one_retry_matches += int(final_match)
        one_retry_blocks += int(final_blocked)
        retries_triggered += int(retry_triggered)
        retries_fixed_exec += int(retry_fixed_exec)
        retries_fixed_match += int(retry_fixed_match)

        a0_latencies.append(a0_lat_ms)
        final_latencies.append(final_lat_ms)

        cb = by_complexity[complexity]
        cb["total"] += 1
        cb["a0_runs"] += int(a0_ran)
        cb["a0_match"] += int(a0_match)
        cb["final_runs"] += int(final_ran)
        cb["final_match"] += int(final_match)
        cb["retries_triggered"] += int(retry_triggered)
        cb["retries_fixed_exec"] += int(retry_fixed_exec)
        cb["retries_fixed_match"] += int(retry_fixed_match)

        record = {
            "index": i,
            "complexity": complexity,
            "question": question,
            "gold_sql": gold_sql,
            "attempts": result.attempts,
            "a0_sql": a0.sanitized_sql or a0.raw_sql,
            "a0_error": a0.blocked_reason or a0.error,
            "a0_ran": a0_ran,
            "a0_match": a0_match,
            "final_sql": result.sql,
            "final_error": result.blocked_reason or result.error,
            "final_ran": final_ran,
            "final_match": final_match,
            "repaired": result.repaired,
            "retry_fixed_match": retry_fixed_match,
            "a0_latency_ms": a0_lat_ms,
            "final_latency_ms": final_lat_ms,
        }
        per_row_records.append(record)

        if retry_triggered:
            a1 = result.trace[1]
            sample = {
                "index": i,
                "complexity": complexity,
                "question": question,
                "gold_sql": gold_sql,
                "attempt_0_sql": a0.sanitized_sql or a0.raw_sql,
                "attempt_0_sqlite_error": a0.error,
                "attempt_1_sql": a1.sanitized_sql or a1.raw_sql,
                "attempt_1_error": a1.blocked_reason or a1.error,
                "attempt_1_executed": a1.executed,
                "exec_match_flipped_to_pass": retry_fixed_match,
            }
            if retry_fixed_exec and len(repair_success_examples) < 3:
                repair_success_examples.append(sample)
            elif (not retry_fixed_exec) and len(repair_failure_examples) < 3:
                repair_failure_examples.append(sample)

        if (i + 1) % 25 == 0 or (i + 1) == total:
            print(
                f"  Progress: {i + 1}/{total} | "
                f"0-retry match={zero_retry_matches}/{i + 1} ({pct_str(zero_retry_matches, i + 1)}) | "
                f"1-retry match={one_retry_matches}/{i + 1} ({pct_str(one_retry_matches, i + 1)}) | "
                f"retries={retries_triggered} (fixed_exec={retries_fixed_exec}, fixed_match={retries_fixed_match})",
                flush=True,
            )

    summary = {
        "model_id": args.model_id,
        "adapter_path": adapter,
        "dataset": str(args.test_data),
        "total": total,
        "zero_retry": {
            "sqlite_runs": zero_retry_runs,
            "sqlite_run_rate_pct": pct_val(zero_retry_runs, total),
            "exec_match": zero_retry_matches,
            "exec_match_pct": pct_val(zero_retry_matches, total),
            "guardrail_blocks": zero_retry_blocks,
            "p50_latency_ms": percentile(a0_latencies, 0.50),
            "p95_latency_ms": percentile(a0_latencies, 0.95),
        },
        "one_retry": {
            "sqlite_runs": one_retry_runs,
            "sqlite_run_rate_pct": pct_val(one_retry_runs, total),
            "exec_match": one_retry_matches,
            "exec_match_pct": pct_val(one_retry_matches, total),
            "guardrail_blocks": one_retry_blocks,
            "retries_triggered": retries_triggered,
            "retries_fixed_exec": retries_fixed_exec,
            "retries_fixed_match": retries_fixed_match,
            "p50_latency_ms": percentile(final_latencies, 0.50),
            "p95_latency_ms": percentile(final_latencies, 0.95),
        },
        "by_complexity": {
            k: {
                **by_complexity[k],
                "a0_match_pct": pct_val(by_complexity[k]["a0_match"], by_complexity[k]["total"]),
                "final_match_pct": pct_val(
                    by_complexity[k]["final_match"], by_complexity[k]["total"]
                ),
            }
            for k in sorted(by_complexity, key=lambda x: COMPLEXITIES.index(x) if x in COMPLEXITIES else 99)
        },
        "sample_repair_successes": repair_success_examples,
        "sample_repair_failures": repair_failure_examples,
        "rows": per_row_records,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print(f"BENCH-HARD 0-RETRY VS 1-RETRY REPAIR ({args.model_id} + {adapter}, n={total})")
    print("=" * 76)
    print(f"{'Metric':<28} {'0-Retry':>16} {'1-Retry':>16} {'Delta':>12}")
    print("-" * 76)
    print(
        f"{'SQLite Runs':<28} "
        f"{f'{zero_retry_runs}/{total} ({pct_str(zero_retry_runs, total)})':>16} "
        f"{f'{one_retry_runs}/{total} ({pct_str(one_retry_runs, total)})':>16} "
        f"{f'+{one_retry_runs - zero_retry_runs}':>12}"
    )
    print(
        f"{'Exec Match':<28} "
        f"{f'{zero_retry_matches}/{total} ({pct_str(zero_retry_matches, total)})':>16} "
        f"{f'{one_retry_matches}/{total} ({pct_str(one_retry_matches, total)})':>16} "
        f"{f'+{one_retry_matches - zero_retry_matches}':>12}"
    )
    print(
        f"{'Guardrail Blocks':<28} "
        f"{zero_retry_blocks:>16} {one_retry_blocks:>16} "
        f"{f'{one_retry_blocks - zero_retry_blocks:+d}':>12}"
    )
    print(
        f"{'Latency p50 (ms)':<28} "
        f"{summary['zero_retry']['p50_latency_ms']:>16.2f} "
        f"{summary['one_retry']['p50_latency_ms']:>16.2f} "
        f"{summary['one_retry']['p50_latency_ms'] - summary['zero_retry']['p50_latency_ms']:>+12.2f}"
    )
    print(
        f"{'Latency p95 (ms)':<28} "
        f"{summary['zero_retry']['p95_latency_ms']:>16.2f} "
        f"{summary['one_retry']['p95_latency_ms']:>16.2f} "
        f"{summary['one_retry']['p95_latency_ms'] - summary['zero_retry']['p95_latency_ms']:>+12.2f}"
    )
    print("-" * 76)
    print(
        f"Retries triggered: {retries_triggered} | "
        f"Fixed SQLite exec: {retries_fixed_exec} | "
        f"Fixed Exec Match: {retries_fixed_match}"
    )

    print("\nPer-Complexity Breakdown:")
    print(f"  {'Complexity':<20} {'N':>4} {'0-Retry Match':>16} {'1-Retry Match':>16} {'Runs (0->1)':>14}")
    print("  " + "-" * 72)
    for comp, cstats in summary["by_complexity"].items():
        n = cstats["total"]
        a0_col = f"{cstats['a0_match']}/{n} ({pct_str(cstats['a0_match'], n)})"
        final_col = f"{cstats['final_match']}/{n} ({pct_str(cstats['final_match'], n)})"
        runs_col = f"{cstats['a0_runs']}->{cstats['final_runs']}"
        print(f"  {comp:<20} {n:>4} {a0_col:>16} {final_col:>16} {runs_col:>14}")

    if repair_success_examples:
        print("\nSample Repair Successes:")
        for ex in repair_success_examples:
            print(f"  [Row {ex['index']} | {ex['complexity']}] Q: {ex['question']}")
            print(f"    Attempt 0 SQL : {ex['attempt_0_sql']}")
            print(f"    SQLite Error  : {ex['attempt_0_sqlite_error']}")
            print(f"    Attempt 1 SQL : {ex['attempt_1_sql']}")
            print(f"    Exec Match    : {'PASS' if ex['exec_match_flipped_to_pass'] else 'FAIL (ran but wrong rows)'}")

    if repair_failure_examples:
        print("\nSample Repair Failures:")
        for ex in repair_failure_examples:
            print(f"  [Row {ex['index']} | {ex['complexity']}] Q: {ex['question']}")
            print(f"    Attempt 0 SQL : {ex['attempt_0_sql']}")
            print(f"    SQLite Error  : {ex['attempt_0_sqlite_error']}")
            print(f"    Attempt 1 SQL : {ex['attempt_1_sql']}")
            print(f"    Attempt 1 Err : {ex['attempt_1_error']}")

    print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
