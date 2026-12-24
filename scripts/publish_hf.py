"""Publish the winning v5 MLX LoRA adapter and Bench-Hard benchmark to Hugging Face Hub.

Reads credentials from the active local Hugging Face authentication session
(never hardcodes tokens). Stages clean temporary upload directories containing
only the required adapter/benchmark artifacts and generated Model/Dataset Cards.

Usage:
  uv run python scripts/publish_hf.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_DIR = ROOT / "adapters-v5-2b"
BENCH_HARD_PATH = ROOT / "data" / "test_hard.jsonl"
GITHUB_REPO = "https://github.com/iworkforpurpose/mlx-lora-text2sql"


def build_model_card(hf_user: str) -> str:
    dataset_repo = f"{hf_user}/text2sql-sqlite-hard-200"
    return f"""---
base_model: mlx-community/Qwen3.5-2B-OptiQ-4bit
library_name: mlx
tags:
- mlx
- lora
- text-to-sql
- qwen3.5
- sqlite
- apple-silicon
datasets:
- gretelai/synthetic_text_to_sql
license: apache-2.0
---

# Qwen3.5-2B Text-to-SQL MLX LoRA (`v5`)

Fine-tuned LoRA adapter on [`mlx-community/Qwen3.5-2B-OptiQ-4bit`](https://huggingface.co/mlx-community/Qwen3.5-2B-OptiQ-4bit) for SQLite text-to-SQL generation on Apple Silicon.

- **Repository:** [{GITHUB_REPO}]({GITHUB_REPO})
- **Hard Benchmark Dataset:** [`{dataset_repo}`](https://huggingface.co/datasets/{dataset_repo})

## Overview & Training Setup

- **Hardware:** MacBook Pro, Apple M3 Pro (36 GB unified memory)
- **Framework:** `mlx==0.31.0`, `mlx-lm==0.30.7`, `transformers==5.2.0`
- **Trainable parameters:** `5.606M` (`0.298%` of 2B parameters; LoRA rank `r=8`, `scale=20.0`, `dropout=0.0`, `num_layers=16`)
- **Peak training RAM:** `11.67 GB` (`11.666 GB`)
- **Schedule:** `iters=600`, `batch_size=2`, `learning_rate=1e-5`, `max_seq_length=512`, `--grad-checkpoint`, `seed=0`
- **Training data:** `5,000` train / `500` valid SQLite-verified, zero-leakage examples curated from [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) across 6 complexity tiers (`<=512` tokens, zero truncations).

## Evaluation Results

All execution metrics were measured in-memory with SQLite (`0.5s` timeout, MySQL DDL modifier sanitization, multiset comparison unless `ORDER BY` is present).

| Setup | Bench-Std Exec (All, `n=130`) | Bench-Std Exec (Non-Vacuous, `n=111`) | Bench-Std SQLite Runs | Bench-Hard (`n=200`) |
|---|---:|---:|---:|---:|
| Upstream `v0` (`0.8B`, `\\nA: `) | 77/130 (59.2%) | 62/111 (55.9%) | 110/130 (84.6%) | 63/200 (31.5%) |
| Upstream `v0` (`0.8B`, `\\nA:`) | 90/130 (69.2%) | 75/111 (67.6%) | 123/130 (94.6%) | 63/200 (31.5%) |
| **`v5` (`2B`, `\\nA:`)** | **99/130 (76.2%)** | **85/111 (76.6%)** | **128/130 (98.5%)** | **97/200 (48.5%)** |

- On `Bench-Hard`, `v5` achieved `175/200 (87.5%)` SQLite-valid runs and `97/200 (48.5%)` exact execution match (`aggregation`: `65.0%`, `subqueries`: `51.7%`, `multiple_joins`: `48.0%`, `window functions`: `10.0%`).

## Critical Prompt Rule: End with `\\nA:` (No Trailing Space)

> [!WARNING]
> **Do NOT end prompts with `"\\nA: "`.** Always end prompts strictly with `"\\nA:"`.

Qwen3.5's BPE tokenizer merges leading spaces into SQL keywords (e.g., `' SELECT'`) while emitting standalone space token `220` (`' '`) before bare digits. Ending the prompt with `"\\nA: "` forces token `220` and steers the model into bare numeric answers instead of SQL queries. Switching from `"\\nA: "` to `"\\nA:"` on `v5` reduced `pred_not_select` format errors from `18/130` to **`0/130`** and raised Bench-Std accuracy from `64.6%` to **`76.2%`**.

## Why This Ships Unfused

Fusing the LoRA adapter into 4-bit weights via default `mlx_lm fuse` dequantizes 4-bit base weights, adds the LoRA delta, and re-quantizes back to 4-bit. On Bench-Std:
- **Runtime base + adapter (`v5`):** `99/130 (76.2%)` all / `85/111 (76.6%)` non-vacuous at `0.86s/example`
- **4-bit quantized fused (`1.4G`):** `91/130 (70.0%)` all / `80/111 (72.1%)` non-vacuous at `0.64s/example`

Shipping the standalone LoRA adapter preserves the full `+6.2pp` all / `+4.5pp` non-vacuous accuracy advantage over 4-bit re-quantization.

## Inference Usage (`mlx-lm`)

```python
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

model, tokenizer = load(
    "mlx-community/Qwen3.5-2B-OptiQ-4bit",
    adapter_path="{hf_user}/qwen3.5-2b-text2sql-mlx-lora",
)

schema = "CREATE TABLE users (id INT PRIMARY KEY, name TEXT, country TEXT);"
question = "How many users are from Canada?"
prompt = f"{{schema.strip()}}\\nQ: {{question.strip()}}\\nA:"  # NO trailing space after A:

sql = generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=200,
    sampler=make_sampler(temp=0.0),
)
print(sql.strip())
```

## Limitations

- **Window functions:** `v5` scores `10.0%` (`3/30`) on `window functions` on `Bench-Hard` (vs. `65.0%` on `aggregation`), often replacing `RANK() OVER (...)` with `ORDER BY ... DESC`.
- **Single-DB evaluation limits:** Synthetic schemas typically contain 1–3 sample `INSERT` rows, so under-constrained queries can pass single-DB execution equality; multi-DB fuzzing would provide stricter semantic coverage.
- **SQLite dialect scope:** Training and evaluation targets SQLite-compatible `SELECT`/`WITH` queries; non-SQLite dialects (`ILIKE`, `DATE_SUB`) are outside scope.
"""


def build_dataset_card(hf_user: str) -> str:
    model_repo = f"{hf_user}/qwen3.5-2b-text2sql-mlx-lora"
    return f"""---
task_categories:
- text-generation
language:
- en
tags:
- text-to-sql
- sqlite
- benchmark
- evaluation
size_categories:
- n<1K
license: apache-2.0
---

# `text2sql-sqlite-hard-200` (`Bench-Hard`)

A frozen, 200-example SQLite-verified text-to-SQL benchmark curated from [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) with zero vacuous queries and zero leakage across training, validation, and standard test splits.

- **Repository:** [{GITHUB_REPO}]({GITHUB_REPO})
- **Adapter Repo:** [`{model_repo}`](https://huggingface.co/{model_repo})

## Dataset Curation & Properties

- **Provenance:** Sampled deterministically (`seed=42`) from the `train` split of `gretelai/synthetic_text_to_sql` after stripping MySQL-only DDL modifiers (`AUTO_INCREMENT`, `UNSIGNED`, `ENGINE=...`, `DEFAULT CHARSET=...`, `COLLATE ...`, `COMMENT '...'`) and verifying execution inside an ephemeral `:memory:` SQLite database (`0.5s` timeout).
- **Exact complexity quotas (`n=200`):**
  - `aggregation`: `60`
  - `subqueries`: `60`
  - `multiple_joins`: `50`
  - `window functions`: `30`
- **Non-vacuous verification:** Every example's gold SQL is verified to execute cleanly in SQLite and return a non-vacuous result (rejecting empty `[]` and `[(None,)]` results).
- **Token budget:** Every example has `<= 512` tokens under the Qwen3.5 tokenizer (`max_tok = 413`).
- **Zero-leakage guarantee:** Programmatically verified `0` normalized `(sql_context, sql_prompt)` overlaps and `0` normalized `sql` overlaps against the standard test split (`1,000` rows) as well as the `5,000`-row curated train and `500`-row validation splits.

## Schema

Each row in `test.jsonl` has two fields:
- `text`: Full prompt + gold query formatted as `<DDL/INSERT>\\nQ: <question>\\nA: <gold_sql>`. When evaluating Qwen3.5 BPE models, strip the trailing space after `\\nA:` (`<DDL/INSERT>\\nQ: <question>\\nA:`) to avoid space token `220`.
- `sql_complexity`: One of `aggregation`, `subqueries`, `multiple_joins`, or `window functions`.

## Baseline Execution-Accuracy Scores (`--no-trailing-space`)

| Model | `aggregation` (60) | `subqueries` (60) | `multiple_joins` (50) | `window functions` (30) | **Total (200)** |
|---|---:|---:|---:|---:|---:|
| `v0` (`Qwen3.5-0.8B`, upstream data) | 26/60 (43.3%) | 23/60 (38.3%) | 11/50 (22.0%) | 3/30 (10.0%) | 63/200 (31.5%) |
| `v2` (`Qwen3.5-0.8B`, curated `data_v2`) | 34/60 (56.7%) | 28/60 (46.7%) | 21/50 (42.0%) | **5/30 (16.7%)** | 88/200 (44.0%) |
| **`v5` (`Qwen3.5-2B`, curated `data_v2`)** | **39/60 (65.0%)** | **31/60 (51.7%)** | **24/50 (48.0%)** | 3/30 (10.0%) | **97/200 (48.5%)** |
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish v5 adapter and Bench-Hard dataset to HF Hub.")
    parser.add_argument("--dry-run", action="store_true", help="Stage files and print cards without uploading.")
    args = parser.parse_args()

    api = HfApi()
    try:
        who = api.whoami()
        hf_user = who["name"]
    except Exception as exc:
        print(f"ERROR: Hugging Face authentication failed: {exc}", file=sys.stderr)
        sys.exit(1)

    weights_path = ADAPTER_DIR / "adapters.safetensors"
    config_path = ADAPTER_DIR / "adapter_config.json"
    for req in (weights_path, config_path, BENCH_HARD_PATH):
        if not req.exists():
            raise FileNotFoundError(f"Required artifact missing: {req}")

    model_repo_id = f"{hf_user}/qwen3.5-2b-text2sql-mlx-lora"
    dataset_repo_id = f"{hf_user}/text2sql-sqlite-hard-200"

    with tempfile.TemporaryDirectory(prefix="hf_model_") as tmp_model_dir:
        model_stage = Path(tmp_model_dir)
        shutil.copy2(weights_path, model_stage / "adapters.safetensors")
        shutil.copy2(config_path, model_stage / "adapter_config.json")
        (model_stage / "README.md").write_text(build_model_card(hf_user), encoding="utf-8")

        if args.dry_run:
            print(f"[DRY RUN] Staged model repo {model_repo_id}: {[p.name for p in model_stage.iterdir()]}")
        else:
            api.create_repo(repo_id=model_repo_id, repo_type="model", private=False, exist_ok=True)
            api.upload_folder(
                folder_path=str(model_stage),
                repo_id=model_repo_id,
                repo_type="model",
                commit_message="Publish Qwen3.5-2B v5 MLX LoRA text-to-SQL adapter and Model Card",
            )

    with tempfile.TemporaryDirectory(prefix="hf_dataset_") as tmp_ds_dir:
        ds_stage = Path(tmp_ds_dir)
        shutil.copy2(BENCH_HARD_PATH, ds_stage / "test.jsonl")
        (ds_stage / "README.md").write_text(build_dataset_card(hf_user), encoding="utf-8")

        if args.dry_run:
            print(f"[DRY RUN] Staged dataset repo {dataset_repo_id}: {[p.name for p in ds_stage.iterdir()]}")
        else:
            api.create_repo(repo_id=dataset_repo_id, repo_type="dataset", private=False, exist_ok=True)
            api.upload_folder(
                folder_path=str(ds_stage),
                repo_id=dataset_repo_id,
                repo_type="dataset",
                commit_message="Publish text2sql-sqlite-hard-200 (Bench-Hard) and Dataset Card",
            )

    print(f"Model URL  : https://huggingface.co/{model_repo_id}")
    print(f"Dataset URL: https://huggingface.co/datasets/{dataset_repo_id}")


if __name__ == "__main__":
    main()
