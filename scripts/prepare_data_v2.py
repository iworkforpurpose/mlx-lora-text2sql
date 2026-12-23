"""Build curated SQLite-verified v2 train/valid sets and frozen Bench-Hard test set.

Reads cached gretelai/synthetic_text_to_sql (train split) and writes:
  - data/test_hard.jsonl  (200 rows, non-vacuous SQLite-verified SELECT/WITH)
  - data_v2/train.jsonl   (5,000 rows, {"text": ...})
  - data_v2/valid.jsonl   (500 rows, {"text": ...})

Reuses sanitize_ddl_for_sqlite / setup_db / run_query_with_timeout /
is_select_query / is_vacuous_result / normalize_sql from scripts/eval_sqlite.py.
"""

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import eval_sqlite as es

ROOT = Path(__file__).parent.parent
STD_TEST_PATH = ROOT / "data" / "test.jsonl"
HARD_TEST_PATH = ROOT / "data" / "test_hard.jsonl"
OUT_DIR = ROOT / "data_v2"

SEED = 42
MAX_SEQ_LEN = 512
MODEL_NAME = "mlx-community/Qwen3.5-0.8B-OptiQ-4bit"

HARD_QUOTAS = {
    "aggregation": 60,
    "subqueries": 60,
    "multiple_joins": 50,
    "window functions": 30,
}

TRAIN_QUOTAS = {
    "basic SQL": 1500,
    "single join": 1000,
    "aggregation": 1000,
    "subqueries": 600,
    "multiple_joins": 500,
    "window functions": 400,
}

VALID_QUOTAS = {
    "basic SQL": 150,
    "single join": 100,
    "aggregation": 100,
    "subqueries": 60,
    "multiple_joins": 50,
    "window functions": 40,
}

TOTAL_TRAIN_VALID_QUOTAS = {
    k: TRAIN_QUOTAS[k] + VALID_QUOTAS[k] for k in TRAIN_QUOTAS
}


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def parse_text_row(text: str) -> tuple[str, str, str]:
    prompt, sql = es.split_text_example(text)
    if "\nQ: " in prompt:
        ctx, q = prompt.split("\nQ: ", 1)
    else:
        ctx, q = prompt, ""
    return ctx.strip(), q.strip(), sql.strip()


def tok_len_with_eos(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not ids or ids[-1] != eos_id):
        return len(ids) + 1
    return len(ids)


def check_row_sqlite(ctx: str, sql: str) -> tuple[bool, bool, bool]:
    """Return (executable, non_vacuous, has_insert)."""
    has_insert = "INSERT INTO" in ctx.upper()
    if not es.is_select_query(sql):
        return False, False, has_insert
    if "CREATE TABLE" not in ctx.upper():
        return False, False, has_insert
    conn = es.setup_db(ctx)
    if conn is None:
        return False, False, has_insert
    try:
        ok, res = es.run_query_with_timeout(conn, sql)
        if not ok:
            return False, False, has_insert
        nonvac = not es.is_vacuous_result(res)
        return True, nonvac, has_insert
    finally:
        conn.close()


def main():
    print(f"Loading tokenizer: {MODEL_NAME}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"Loading existing standard test set: {STD_TEST_PATH}")
    std_test_rows = [json.loads(line) for line in STD_TEST_PATH.read_text().splitlines()]
    assert len(std_test_rows) == 1000, f"Expected 1000 rows in {STD_TEST_PATH}, got {len(std_test_rows)}"

    forbidden_pairs = set()
    forbidden_sqls = set()
    for row in std_test_rows:
        ctx, q, sql = parse_text_row(row["text"])
        forbidden_pairs.add((norm_text(ctx), norm_text(q)))
        forbidden_sqls.add(es.normalize_sql(sql))

    print("Loading cached gretelai/synthetic_text_to_sql (train split)...")
    ds = load_dataset("gretelai/synthetic_text_to_sql", split="train")
    print(f"  Total HF train rows: {len(ds):,}")

    # Deterministic shuffle across all rows
    rng = random.Random(SEED)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    hard_buckets: dict[str, list[dict]] = defaultdict(list)
    tv_buckets: dict[str, list[dict]] = defaultdict(list)

    used_pairs = set(forbidden_pairs)
    used_sqls = set(forbidden_sqls)

    def quotas_met() -> bool:
        for k, q in HARD_QUOTAS.items():
            if len(hard_buckets[k]) < q:
                return False
        for k, q in TOTAL_TRAIN_VALID_QUOTAS.items():
            if len(tv_buckets[k]) < q:
                return False
        return True

    checked = 0
    for idx in indices:
        if quotas_met():
            break
        row = ds[idx]
        comp = row["sql_complexity"]
        need_hard = comp in HARD_QUOTAS and len(hard_buckets[comp]) < HARD_QUOTAS[comp]
        need_tv = (
            comp in TOTAL_TRAIN_VALID_QUOTAS
            and len(tv_buckets[comp]) < TOTAL_TRAIN_VALID_QUOTAS[comp]
        )
        if not need_hard and not need_tv:
            continue

        ctx = (row["sql_context"] or "").strip()
        q = (row["sql_prompt"] or "").strip()
        sql = (row["sql"] or "").strip()
        if not ctx or not q or not sql:
            continue

        pair_key = (norm_text(ctx), norm_text(q))
        sql_key = es.normalize_sql(sql)
        if pair_key in used_pairs or sql_key in used_sqls:
            continue

        checked += 1
        text = f"{ctx}\nQ: {q}\nA: {sql}"
        n_tok = tok_len_with_eos(tok, text)
        if n_tok > MAX_SEQ_LEN:
            continue

        ok_exec, nonvac, has_insert = check_row_sqlite(ctx, sql)
        if not ok_exec:
            continue

        rec = {
            "text": text,
            "sql_complexity": comp,
            "has_insert": has_insert,
            "nonvac": nonvac,
            "n_tok": n_tok,
        }

        # Fill Bench-Hard first (strictly non-vacuous)
        if need_hard and nonvac:
            hard_buckets[comp].append(rec)
            used_pairs.add(pair_key)
            used_sqls.add(sql_key)
            continue

        # Otherwise fill train/valid with smart vacuous rule
        if need_tv:
            if has_insert and not nonvac:
                continue
            tv_buckets[comp].append(rec)
            used_pairs.add(pair_key)
            used_sqls.add(sql_key)

    print(f"  Candidate rows verified via SQLite: {checked:,}")

    # Verify all quotas met before writing anything
    missing = []
    for k, q in HARD_QUOTAS.items():
        if len(hard_buckets[k]) < q:
            missing.append(f"test_hard[{k}]: {len(hard_buckets[k])}/{q}")
    for k, q in TOTAL_TRAIN_VALID_QUOTAS.items():
        if len(tv_buckets[k]) < q:
            missing.append(f"train+valid[{k}]: {len(tv_buckets[k])}/{q}")
    if missing:
        raise RuntimeError(f"Could not meet quotas: {missing}")

    # Assemble splits (shuffle deterministically)
    hard_all = [r for k in HARD_QUOTAS for r in hard_buckets[k]]
    train_all = []
    valid_all = []
    for k in TRAIN_QUOTAS:
        bucket = tv_buckets[k]
        train_all.extend(bucket[: TRAIN_QUOTAS[k]])
        valid_all.extend(bucket[TRAIN_QUOTAS[k] :])

    rng.shuffle(hard_all)
    rng.shuffle(train_all)
    rng.shuffle(valid_all)

    # Write files
    HARD_TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(HARD_TEST_PATH, "w") as f:
        for r in hard_all:
            f.write(json.dumps({"text": r["text"], "sql_complexity": r["sql_complexity"]}) + "\n")

    with open(OUT_DIR / "train.jsonl", "w") as f:
        for r in train_all:
            f.write(json.dumps({"text": r["text"]}) + "\n")

    with open(OUT_DIR / "valid.jsonl", "w") as f:
        for r in valid_all:
            f.write(json.dumps({"text": r["text"]}) + "\n")

    # Independent zero-leakage verification from disk
    def load_keys(path: Path) -> tuple[set, set]:
        pairs, sqls = set(), set()
        for line in path.read_text().splitlines():
            d = json.loads(line)
            ctx, q, sql = parse_text_row(d["text"])
            pairs.add((norm_text(ctx), norm_text(q)))
            sqls.add(es.normalize_sql(sql))
        return pairs, sqls

    std_pairs, std_sqls = load_keys(STD_TEST_PATH)
    hard_pairs, hard_sqls = load_keys(HARD_TEST_PATH)
    tr_pairs, tr_sqls = load_keys(OUT_DIR / "train.jsonl")
    va_pairs, va_sqls = load_keys(OUT_DIR / "valid.jsonl")

    all_test_pairs = std_pairs | hard_pairs
    all_test_sqls = std_sqls | hard_sqls
    all_tv_pairs = tr_pairs | va_pairs
    all_tv_sqls = tr_sqls | va_sqls

    pair_overlap = len(all_tv_pairs & all_test_pairs)
    sql_overlap = len(all_tv_sqls & all_test_sqls)
    tv_internal_pair_overlap = len(tr_pairs & va_pairs)
    tv_internal_sql_overlap = len(tr_sqls & va_sqls)
    std_hard_pair_overlap = len(std_pairs & hard_pairs)
    std_hard_sql_overlap = len(std_sqls & hard_sqls)

    assert pair_overlap == 0, f"Pair leakage train+valid vs test: {pair_overlap}"
    assert sql_overlap == 0, f"SQL leakage train+valid vs test: {sql_overlap}"
    assert tv_internal_pair_overlap == 0, f"Pair leakage train vs valid: {tv_internal_pair_overlap}"
    assert tv_internal_sql_overlap == 0, f"SQL leakage train vs valid: {tv_internal_sql_overlap}"
    assert std_hard_pair_overlap == 0, f"Pair leakage test_std vs test_hard: {std_hard_pair_overlap}"
    assert std_hard_sql_overlap == 0, f"SQL leakage test_std vs test_hard: {std_hard_sql_overlap}"

    # Summary stats
    for name, items in [("test_hard", hard_all), ("train", train_all), ("valid", valid_all)]:
        comp_cnt = Counter(r["sql_complexity"] for r in items)
        n_ins = sum(1 for r in items if r["has_insert"])
        n_so = len(items) - n_ins
        n_nv = sum(1 for r in items if r["nonvac"])
        max_tok = max(r["n_tok"] for r in items)
        print(f"\n[{name}] total={len(items)} | with_insert={n_ins} schema_only={n_so} | nonvac={n_nv} | max_tok={max_tok}")
        for k, v in sorted(comp_cnt.items(), key=lambda x: -x[1]):
            print(f"  {k:<20} {v:>5}")

    print("\n=== LEAK CHECK PASSED ===")
    print(f"  (train+valid) ∩ (test_std+test_hard): pairs={pair_overlap}, sql={sql_overlap}")
    print(f"  train ∩ valid:                        pairs={tv_internal_pair_overlap}, sql={tv_internal_sql_overlap}")
    print(f"  test_std ∩ test_hard:                 pairs={std_hard_pair_overlap}, sql={std_hard_sql_overlap}")


if __name__ == "__main__":
    main()
