<div align="center">

# MLX LoRA Text-to-SQL — Apple Silicon Engineering Lab Report

*Controlled LoRA fine-tuning, BPE prompt diagnostics, zero-leakage curation, and SQLite execution evaluation on Apple Silicon.*

<p>
  <img src="https://img.shields.io/badge/Apple_Silicon-M3_Pro_36GB-000000?style=for-the-badge&logo=apple&logoColor=white" alt="Apple Silicon M3 Pro 36GB" />
  <img src="https://img.shields.io/badge/MLX-mlx__lm_0.30.7-0A84FF?style=for-the-badge&logo=apple&logoColor=white" alt="MLX mlx_lm 0.30.7" />
  <img src="https://img.shields.io/badge/Models-Qwen3.5_0.8B_%26_2B-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Models Qwen3.5 0.8B and 2B" />
  <img src="https://img.shields.io/badge/Eval-SQLite_Execution-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite Execution Evaluation" />
  <img src="https://img.shields.io/badge/Peak_Train_RAM-11.7_GB-FF6B35?style=for-the-badge" alt="Peak Train RAM 11.7 GB" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
</p>

[![CI](https://github.com/iworkforpurpose/mlx-lora-text2sql/actions/workflows/ci.yml/badge.svg)](https://github.com/iworkforpurpose/mlx-lora-text2sql/actions/workflows/ci.yml)
[![HF Adapter](https://img.shields.io/badge/%F0%9F%A4%97_Adapter-qwen3.5--2b--text2sql--mlx--lora-FFD21E?style=flat-square)](https://huggingface.co/vighneshnamaig/qwen3.5-2b-text2sql-mlx-lora)
[![HF Dataset](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-text2sql--sqlite--hard--200-FF9D00?style=flat-square)](https://huggingface.co/datasets/vighneshnamaig/text2sql-sqlite-hard-200)

> *Built as an ablation and engineering extension on top of [`sciences44/mlx-lora-finetune`](https://github.com/sciences44/mlx-lora-finetune) (used as the upstream `v0` starting baseline).*

[Headline Results](#headline-results) • [Production Serving](#production-serving-ast-guardrails--self-repair-benchmark) • [Architecture](#architecture) • [Key Findings](#key-findings) • [Experiment Tables](#experiment-tables) • [Reproduce](#reproduce) • [Repo Map](#repo-map) • [Limitations](#limitations)

</div>

---

Local LoRA fine-tuning and evaluation for **Text-to-SQL** on Apple Silicon (`MacBook Pro, M3 Pro 36 GB unified memory`), using `mlx`, `mlx_lm==0.30.7`, and `transformers==5.2.0` (`uv` managed) on [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql).

## Headline Results

| Stage | Model & Setup | Bench-Std Exec (All / Non-Vacuous) | Bench-Std SQLite Runs | Bench-Hard Exec (`n=200` Non-Vacuous) |
|---|---|---:|---:|---:|
| Untouched Base | `Qwen3.5-0.8B-OptiQ-4bit` (`\nA: `) | 0/130 (0.0%) / 0/111 (0.0%) | 0/130 (0.0%) | — |
| Upstream `v0` | `0.8B`, `data/`, `\nA: ` | 77/130 (59.2%) / 62/111 (55.9%) | 110/130 (84.6%) | 63/200 (31.5%) |
| **Final `v5` (`notrail`)** | **`Qwen3.5-2B-OptiQ-4bit`, `data_v2/`, `\nA:`** | **99/130 (76.2%) / 85/111 (76.6%)** | **128/130 (98.5%)** | **97/200 (48.5%)** |

> [!IMPORTANT]
> Across controlled single-variable ablations, fixing a single BPE trailing-space mismatch, curating SQLite-verified zero-leakage multi-complexity data, and scaling from `0.8B` to `2B` yielded **+20.7pp** non-vacuous Bench-Std execution accuracy (`55.9%` → `76.6%`), **+17.0pp** Bench-Hard execution accuracy (`31.5%` → `48.5%`), and **100% elimination of non-SQL format failures** (`0/200` `WRONG`, `98.5%` SQLite-valid queries).

*(Bench-Std = first 200 rows of [`data/test.jsonl`](data/test.jsonl): `130` SQLite-executable gold `SELECT`/`WITH` queries, `111` non-vacuous. Bench-Hard = [`data/test_hard.jsonl`](data/test_hard.jsonl): `200` strictly SQLite-verified, non-vacuous complex queries.)*

### Live Guarded Inference Demo (`MODEL_BACKEND=mlx`)

https://github.com/user-attachments/assets/d7f805d7-3562-4c0a-8660-2f892dc4df17

---

## Production Serving, AST Guardrails & Self-Repair Benchmark

A cross-platform FastAPI service wraps the `v5` adapter behind a deterministic defense-in-depth pipeline with top-level MLX decoupling (runs with `MODEL_BACKEND=mlx` on Apple Silicon and `MODEL_BACKEND=mock` in Linux Docker/CI).

### Defense-in-Depth Pipeline

1. **BPE-Safe Prompt & Extraction ([`app/prompt.py`](app/prompt.py))** — Ends all generation and repair prompts strictly in `\nA:` (zero trailing space, avoiding Qwen3.5 space token `220`) while stripping Markdown fences without masking stacked multi-statement payloads.
2. **Deterministic AST Guardrail ([`app/guardrail.py`](app/guardrail.py))** — Parses candidate SQL via `sqlglot` (`read="sqlite"`), enforcing a single read-only root (`Select`, `SetOperation`, or `Subquery`), rejecting all DDL/DML/admin AST nodes (`Insert`, `Update`, `Delete`, `Drop`, `Alter`, `Create`, `Command`, `Pragma`, `Attach`, `Detach`, `Transaction`, `Commit`, `Rollback`, `Into`, `Copy`, etc.), resolving physical tables vs. CTE aliases with `sqlglot.optimizer.scope.build_scope`, blocking SQLite system tables (`sqlite_*`, `pragma_*`) and dangerous functions (`load_extension`, `pragma_*`), enforcing schema table allowlists, and clamping/injecting `LIMIT 100`.
3. **Ephemeral SQLite Sandbox ([`app/executor.py`](app/executor.py))** — Creates a fresh `:memory:` SQLite database per request, applies MySQL-sanitized DDL under timeout, locks the connection with `PRAGMA query_only = ON` prior to executing user SQL, enforces a `0.5s` `set_progress_handler` timeout, and clears the progress handler before `conn.close()`.
4. **FastAPI Service & Telemetry ([`app/server.py`](app/server.py), [`app/model_backend.py`](app/model_backend.py))** — Exposes `POST /v1/query`, `GET /health`, and `GET /metrics` with structured JSON logs, thread-safe rolling p50/p95 latency tracking, and pluggable `MODEL_BACKEND=mlx|mock`.

### 0-Retry vs. 1-Retry Self-Repair on `Bench-Hard` (`n=200`, `v5 2B`)

Measured with [`scripts/eval_repair.py`](scripts/eval_repair.py) (`Qwen3.5-2B-OptiQ-4bit` + `adapters-v5-2b`, `max_rows=100`, `timeout_s=0.5`, `enforce_schema_tables=True`):

| Metric | 0-Retry | 1-Retry | Delta |
|---|---:|---:|---:|
| SQLite Runs | 175/200 (87.5%) | 177/200 (88.5%) | +2 (+1.0pp) |
| Exec Match | 97/200 (48.5%) | 97/200 (48.5%) | +0 (+0.0pp) |
| Guardrail Blocks | 4 | 4 | +0 |
| Latency p50 | 913 ms | 935 ms | +21 ms |
| Latency p95 | 1,613 ms | 2,772 ms | +1,159 ms (+72%) |

> [!NOTE]
> Single-turn 2B LoRA triggered `21` SQLite retries and repaired execution on `2/21` queries (`0` Exec Match recoveries) while adding `+72%` (`+1,159 ms`) to p95 tail latency. Consequently, `QueryRequest.max_retries` defaults to **`0`** (`max_retries=1..2` remains opt-in).

### Serving & Test Quickstart

```bash
# Local Apple Silicon serving (loads Qwen3.5-2B-OptiQ-4bit + adapters-v5-2b)
uv sync
MODEL_BACKEND=mlx uv run uvicorn app.server:app --host 127.0.0.1 --port 8000

# Run the reproducible 3-step live demo against a running server
uv run python scripts/demo_live.py

# Cross-platform Docker serving (Linux mock mode)
docker build -t mlx-lora-text2sql:ci .
docker run --rm -p 8000:8000 -e MODEL_BACKEND=mock mlx-lora-text2sql:ci

# Run full unit, API, and eval_sqlite regression test suite
uv run pytest -v
```

---

## Architecture

```mermaid
flowchart LR
    A["gretelai/synthetic_text_to_sql"] --> B["prepare_data_v2.py (SQLite filter + 0-leakage split)"]
    B --> C["MLX LoRA Ablations (0.8B / 2B, r=4/8/16, mask, cosine LR)"]
    C --> D["evaluate.py (--no-trailing-space BPE fix)"]
    D --> E["eval_sqlite.py (in-memory SQLite, non-vacuous check)"]
    C --> F["mlx_lm fuse (4-bit latency vs accuracy parity)"]
```

---

## Key Findings

1. **Upstream reproducibility fixes**
   - Fixed stale HuggingFace repo IDs (`-4bit-OptiQ` → `-OptiQ-4bit`) and a stray leading quote on `MODEL=` in [`scripts/train.sh`](scripts/train.sh).
   - `mlx_lm==0.30.7`'s `CompletionsDataset.process` crashes (`UndefinedError: dict object has no element 0`) because it passes `messages[0]` instead of `[messages[0]]` to `apply_chat_template`. [`scripts/train_masked.py`](scripts/train_masked.py) patches `CompletionsDataset.process` in memory for raw non-chat prompt masking without touching `.venv/`.

2. **Real SQLite execution evaluation vs. character exact match**
   - [`scripts/eval_sqlite.py`](scripts/eval_sqlite.py) runs gold and predicted SQL inside an in-memory SQLite database (`0.5s` timeout, MySQL DDL modifier sanitization, multiset comparison unless `ORDER BY` is present).
   - On `v0`, legacy exact string match on the 130 gold-executable queries was `48/130 (36.9%)`, whereas SQLite execution match was `77/130 (59.2%)` — exposing **+22.3pp exact-match false negatives** (valid aliases, `JOIN` vs `INNER JOIN`, column ordering) alongside `19/130 (14.6%)` vacuous gold results (`[]` or `[(None,)]`) in [`data/test.jsonl`](data/test.jsonl).

3. **BPE trailing-space tokenization bug (`"\nA: "` vs `"\nA:"`)**
   - Qwen3.5's BPE tokenizer merges leading spaces into SQL keywords while emitting standalone space token `220` before bare digits:
     - `'Q: test?\nA: SELECT COUNT(*)'` → `[..., (32, 'A'), (25, ':'), (18519, ' SELECT'), ...]`
     - `'Q: test?\nA: 1'` → `[..., (32, 'A'), (25, ':'), (220, ' '), (16, '1')]`
     - `'Q: test?\nA: '` → `[..., (32, 'A'), (25, ':'), (220, ' ')]`
   - Ending prompts with `"\nA: "` forced token `220` (`' '`), steering generation into bare numbers (`1`, `400`, `1200`). Adding `--no-trailing-space` (`"\nA:"`) in [`scripts/evaluate.py`](scripts/evaluate.py) dropped `pred_not_select` to **`0/200`** across all 7 models (`100.0%` SQL rate), revealing that `v3_r16` (`44.6% → 72.3%`) and `v4` (`40.8% → 72.3%`) only appeared broken under `"\nA: "`.

4. **Zero-leakage SQLite-verified multi-complexity curation (`data_v2/` + `Bench-Hard`)**
   - [`scripts/prepare_data_v2.py`](scripts/prepare_data_v2.py) curates `5,000` train / `500` valid rows across 6 complexities (`basic SQL` 1500/150, `single join` 1000/100, `aggregation` 1000/100, `subqueries` 600/60, `multiple_joins` 500/50, `window functions` 400/40) and a frozen 200-row non-vacuous [`data/test_hard.jsonl`](data/test_hard.jsonl), verifying `<=512` tokens (`max=444/466/413`, `0` training truncations) and zero normalized `(sql_context, sql_prompt)` or `sql` leakage across all splits.
   - Under `--no-trailing-space`, `v2` (`0.8B`) gains **+12.5pp** over `v0` on Bench-Hard (`31.5% → 44.0%`) and **+4.5pp** non-vacuous on Bench-Std (`67.6% → 72.1%`). Scaling to `2B` (`v5`) lifts Bench-Hard to **48.5%** (`+17.0pp` over `v0`).

5. **4-bit LoRA fusing re-quantization trade-off**
   - Default `mlx_lm fuse` (`dequantize=False`) dequantizes 4-bit weights, adds `scale * (lora_b.T @ lora_a.T)`, and re-quantizes back to 4-bit (`nn.QuantizedLinear.from_linear`).

> [!NOTE]
> The resulting `1.4G` standalone fused model (`models/qwen3.5-2b-text2sql-fused`) runs **25.5% faster** (`0.64s/ex` vs `0.86s/ex` with runtime adapter), at a **-6.2pp all / -4.5pp non-vacuous** Bench-Std accuracy drop (`76.2%/76.6% → 70.0%/72.1%`; `123/200` byte-identical generated queries).

### Real Example from Saved Evaluation Outputs (`data/test.jsonl` row `0`)

```sql
-- Prompt (schema + sample rows + question)
CREATE TABLE sustainable_urbanism (id INT, city VARCHAR(50), project_type VARCHAR(50));
INSERT INTO sustainable_urbanism (id, city, project_type) VALUES (1, 'Oakland', 'Affordable Housing'), (2, 'Seattle', 'Green Spaces');
Q: How many sustainable urbanism projects are in Oakland?

-- Gold SQL:
SELECT COUNT(*) FROM sustainable_urbanism WHERE city = 'Oakland';

-- Baseline / v0 (\nA: ) / v2 (\nA: )  [WRONG: BPE space token 220 triggers bare answer]
1

-- v2 (--no-trailing-space \nA:)       [SQLite PASS on 2-row sample DB, but leaks extra filter]
SELECT COUNT(*) FROM sustainable_urbanism WHERE city = 'Oakland' AND project_type = 'Affordable Housing';

-- v5 2B (--no-trailing-space \nA:)    [EXACT match]
SELECT COUNT(*) FROM sustainable_urbanism WHERE city = 'Oakland';
```

---

## Experiment Tables

All training runs used `iters=600`, `batch_size=2`, `num_layers=16`, `max_seq_length=512`, `--grad-checkpoint`, `seed=0`, `lora_parameters.scale=20.0` (`dropout=0.0`). In `mlx_lm`, `scale` multiplies `(x @ A) @ B` directly without dividing by `rank`.

### Main Controlled Ablations (Bench-Std, Fixed `\nA:` Prompt)

| Run | Model | Data | Key Variable | Trainable Params | Peak RAM | Exec All (130) | Exec Non-Vac (111) | SQLite Runs | Format Fails | Latency |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline`* | 0.8B | — | Untouched base (`\nA: `) | — | — | 0/130 (0.0%) | 0/111 (0.0%) | 0/130 (0.0%) | 130 | 1.79s |
| `v0` | 0.8B | `data/` | Unmasked `r=8`, `lr=1e-5` | 3.608M (0.479%) | 12.056 GB | 90/130 (69.2%) | 75/111 (67.6%) | 123/130 (94.6%) | 0 | 0.45s |
| `v1` | 0.8B | `data_masked/` | `--mask-prompt` | 3.608M (0.479%) | 12.056 GB | 87/130 (66.9%) | 72/111 (64.9%) | 119/130 (91.5%) | 0 | 0.45s |
| `v2` | 0.8B | `data_v2/` | Curated data (`r=8`, `1e-5`) | 3.608M (0.479%) | 10.628 GB | 94/130 (72.3%) | 80/111 (72.1%) | 122/130 (93.8%) | 0 | 0.43s |
| `v3_r4` | 0.8B | `data_v2/` | Rank [`r=4`](configs/v3_r4.yaml) | 1.804M (0.240%) | 10.633 GB | 92/130 (70.8%) | 77/111 (69.4%) | 119/130 (91.5%) | 0 | 0.45s |
| `v3_r16` | 0.8B | `data_v2/` | Rank [`r=16`](configs/v3_r16.yaml) | 7.215M (0.959%) | 10.718 GB | 94/130 (72.3%) | 81/111 (73.0%) | 119/130 (91.5%) | 0 | 0.49s |
| `v4` | 0.8B | `data_v2/` | [`5e-5→5e-6` cosine](configs/v4_lr5e5_cosine.yaml) | 3.608M (0.479%) | 10.662 GB | 94/130 (72.3%) | 80/111 (72.1%) | 119/130 (91.5%) | 0 | 0.44s |
| **`v5`** | **2B** | `data_v2/` | **Model scale `2B` (`r=8`, `1e-5`)** | **5.606M (0.298%)** | **11.666 GB** | **99/130 (76.2%)** | **85/111 (76.6%)** | **128/130 (98.5%)** | **0** | 0.86s |
| `v5-fused` | 2B | `data_v2/` | 4-bit quantized fused (`1.4G`) | — | — | 91/130 (70.0%) | 80/111 (72.1%) | 126/130 (96.9%) | 0 | **0.64s** |

*\*Untouched `Baseline` was evaluated only with the default `\nA: ` prompt. Format Fails = `pred_not_select` on the 130 gold-executable queries.*

### BPE Trailing-Space Impact (`\nA: ` vs `\nA:`)

<details>
<summary>Expand full before/after Bench-Std re-scoring table across v0 through v5</summary>

| Run | Default `\nA: ` Exec All | Fixed `\nA:` Exec All | Δ Exec All | Default `\nA: ` Non-Vac | Fixed `\nA:` Non-Vac | Δ Non-Vac | Default Runs / Lat | Fixed Runs / Lat | `pns` (`\nA: ` → `\nA:`) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `v0` | 77/130 (59.2%) | 90/130 (69.2%) | +10.0pp | 62/111 (55.9%) | 75/111 (67.6%) | +11.7pp | 110/130 (84.6%) / 0.42s | 123/130 (94.6%) / 0.45s | 10 → **0** |
| `v1` | 68/130 (52.3%) | 87/130 (66.9%) | +14.6pp | 53/111 (47.7%) | 72/111 (64.9%) | +17.2pp | 99/130 (76.2%) / 0.41s | 119/130 (91.5%) / 0.45s | 20 → **0** |
| `v2` | 69/130 (53.1%) | 94/130 (72.3%) | +19.2pp | 55/111 (49.5%) | 80/111 (72.1%) | +22.6pp | 92/130 (70.8%) / 0.53s | 122/130 (93.8%) / 0.43s | 27 → **0** |
| `v3_r4` | 62/130 (47.7%) | 92/130 (70.8%) | +23.1pp | 48/111 (43.2%) | 77/111 (69.4%) | +26.2pp | 84/130 (64.6%) / 0.40s | 119/130 (91.5%) / 0.45s | 35 → **0** |
| `v3_r16` | 58/130 (44.6%) | 94/130 (72.3%) | +27.7pp | 45/111 (40.5%) | 81/111 (73.0%) | +32.5pp | 84/130 (64.6%) / 0.43s | 119/130 (91.5%) / 0.49s | 36 → **0** |
| `v4` | 53/130 (40.8%) | 94/130 (72.3%) | +31.5pp | 42/111 (37.8%) | 80/111 (72.1%) | +34.3pp | 72/130 (55.4%) / 0.42s | 119/130 (91.5%) / 0.44s | 47 → **0** |
| `v5` | 84/130 (64.6%) | **99/130 (76.2%)** | +11.6pp | 70/111 (63.1%) | **85/111 (76.6%)** | +13.5pp | 110/130 (84.6%) / 0.80s | **128/130 (98.5%)** / 0.86s | 18 → **0** |

</details>

### Bench-Hard Per-Complexity Breakdown (`data/test_hard.jsonl`, `--no-trailing-space`)

| Complexity | `n` | `v0` (`0.8B`) | `v2` (`0.8B`) | **`v5` (`2B`)** | Δ `v5` vs `v0` |
|---|---:|---:|---:|---:|---:|
| `aggregation` | 60 | 26/60 (43.3%) | 34/60 (56.7%) | **39/60 (65.0%)** | +21.7pp |
| `subqueries` | 60 | 23/60 (38.3%) | 28/60 (46.7%) | **31/60 (51.7%)** | +13.4pp |
| `multiple_joins` | 50 | 11/50 (22.0%) | 21/50 (42.0%) | **24/50 (48.0%)** | +26.0pp |
| `window functions` | 30 | 3/30 (10.0%) | **5/30 (16.7%)** | 3/30 (10.0%) | 0.0pp |
| **TOTAL** | **200** | **63/200 (31.5%)** | **88/200 (44.0%)** | **97/200 (48.5%)** | **+17.0pp** |

*(Default `\nA: ` Bench-Hard totals — `v0`: `63/200 (31.5%)`; `v2`: `79/200 (39.5%)`; `v5`: `91/200 (45.5%)`.)*

<details>
<summary>Expand default "\nA: " Bench-Hard per-complexity breakdown</summary>

| Complexity | `n` | `v0` (`0.8B`, `\nA: `) | `v2` (`0.8B`, `\nA: `) | `v5` (`2B`, `\nA: `) |
|---|---:|---:|---:|---:|
| `aggregation` | 60 | 25/60 (41.7%) | 35/60 (58.3%) | 38/60 (63.3%) |
| `subqueries` | 60 | 21/60 (35.0%) | 19/60 (31.7%) | 26/60 (43.3%) |
| `multiple_joins` | 50 | 13/50 (26.0%) | 20/50 (40.0%) | 23/50 (46.0%) |
| `window functions` | 30 | 4/30 (13.3%) | 5/30 (16.7%) | 4/30 (13.3%) |
| **TOTAL** | **200** | **63/200 (31.5%)** | **79/200 (39.5%)** | **91/200 (45.5%)** |

</details>

---

## Reproduce

```bash
# 1. Install locked environment (Apple Silicon Mac, Python >=3.10, uv)
uv sync

# 2. Build zero-leakage SQLite-verified data_v2/{train,valid}.jsonl and data/test_hard.jsonl
uv run python scripts/prepare_data_v2.py

# 3. Fine-tune Qwen3.5-2B-OptiQ-4bit with MLX LoRA (v5 settings)
uv run python -m mlx_lm lora \
  --model mlx-community/Qwen3.5-2B-OptiQ-4bit \
  --data data_v2 --train --iters 600 --batch-size 2 --num-layers 16 \
  --learning-rate 1e-5 --max-seq-length 512 --grad-checkpoint --seed 0 \
  --adapter-path adapters-v5-2b

# 4. Evaluate with --no-trailing-space on Bench-Std and Bench-Hard
uv run python scripts/evaluate.py --model mlx-community/Qwen3.5-2B-OptiQ-4bit \
  --adapter-path adapters-v5-2b --test-data data/test.jsonl --no-baseline --no-trailing-space --num-samples 200

# 5. Score execution accuracy against in-memory SQLite (and optionally fuse standalone 4-bit model)
uv run python scripts/eval_sqlite.py --test-data data/test.jsonl results/outputs_finetuned.jsonl
# Optional standalone 4-bit fuse:
# uv run python -m mlx_lm fuse --model mlx-community/Qwen3.5-2B-OptiQ-4bit --adapter-path adapters-v5-2b --save-path models/qwen3.5-2b-text2sql-fused
```

---

## Repo Map

- [`app/`](app/) — Guarded serving core ([`prompt.py`](app/prompt.py), [`guardrail.py`](app/guardrail.py), [`executor.py`](app/executor.py), [`repair.py`](app/repair.py), [`model_backend.py`](app/model_backend.py), [`server.py`](app/server.py))
- [`tests/`](tests/) — Phase 1–3 tests ([`test_phase1.py`](tests/test_phase1.py), [`test_api.py`](tests/test_api.py), [`test_eval_sqlite.py`](tests/test_eval_sqlite.py))
- [`Dockerfile`](Dockerfile) & [`.dockerignore`](.dockerignore) — `python:3.12-slim` + `uv` production container (`MODEL_BACKEND=mock`)
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml) — Ubuntu `test` (`pytest`) + `docker` build/smoke CI jobs
- [`assets/demo.gif`](assets/demo.gif) & [`demo.tape`](demo.tape) — Live terminal showcase recording
- [`configs/`](configs/) — Single-variable YAML ablation overrides ([`v3_r4.yaml`](configs/v3_r4.yaml), [`v3_r16.yaml`](configs/v3_r16.yaml), [`v4_lr5e5_cosine.yaml`](configs/v4_lr5e5_cosine.yaml))
- `data/`
  - [`train.jsonl`](data/train.jsonl) / [`valid.jsonl`](data/valid.jsonl) / [`test.jsonl`](data/test.jsonl) — Original upstream splits (`5,000` / `500` / `1,000` rows)
  - [`test_hard.jsonl`](data/test_hard.jsonl) — Frozen SQLite-verified Bench-Hard (`200` non-vacuous rows)
- `results/`
  - Training logs: [`train_v0.log`](results/train_v0.log), [`train_v1.log`](results/train_v1.log), [`train_v2.log`](results/train_v2.log), [`train_v3_r4.log`](results/train_v3_r4.log), [`train_v3_r16.log`](results/train_v3_r16.log), [`train_v4.log`](results/train_v4.log), [`train_v5_2b.log`](results/train_v5_2b.log)
- `scripts/`
  - [`prepare_data.py`](scripts/prepare_data.py) — Upstream dataset generator
  - [`prepare_data_v2.py`](scripts/prepare_data_v2.py) — SQLite-verified, zero-leakage `data_v2/` & Bench-Hard builder
  - [`train.sh`](scripts/train.sh) — Baseline training shell wrapper
  - [`train_masked.py`](scripts/train_masked.py) — In-memory `CompletionsDataset` patch for raw prompt masking
  - [`evaluate.py`](scripts/evaluate.py) — Generation runner (`--test-data`, `--no-trailing-space`)
  - [`eval_sqlite.py`](scripts/eval_sqlite.py) — In-memory SQLite execution evaluator
  - [`eval_repair.py`](scripts/eval_repair.py) — 0-retry vs. 1-retry Bench-Hard self-repair benchmark
  - [`publish_hf.py`](scripts/publish_hf.py) — Hugging Face Hub publisher for `v5` adapter & Bench-Hard dataset
  - [`demo_live.py`](scripts/demo_live.py) — Live 3-step FastAPI demo script

---

## Limitations

- **Single-DB execution false positives:** Many synthetic schemas include only 1–3 sample `INSERT` rows, allowing under-constrained predictions (e.g., omitted or over-specific `WHERE` clauses) to pass SQLite result equality. Multi-DB test-suite fuzzing is needed for stricter semantic verification.
- **`window functions` bottleneck:** Even `v5` (`2B`) achieves only `10.0%–16.7%` on `window functions` (vs `65.0%` on `aggregation`), often omitting `RANK() OVER (...)` in favor of `ORDER BY ... DESC`. Targeted upsampling or scaling to a `7B`/`8B` base model should help close this gap.
- **Serving vs. fusing trade-off:** Re-quantized 4-bit fusing lowers inference latency by `25.5%` (`0.64s/ex`) inside a `1.4G` standalone artifact at a `-4.5pp` non-vacuous accuracy cost; benchmarking `mlx_lm fuse --dequantize` (fp16 merged weights) vs. serving quantized base + `adapters-v5-2b` would test whether fp16 fusing recovers full adapter parity.
- **Dataset dialect & label noise:** `37/200` gold queries in `data/test.jsonl` use non-SQLite syntax (e.g., `DATE_SUB`, `ILIKE`), `27/200` are non-`SELECT` DDL/DML, and raw `data/train.jsonl` contains occasional synthetic label bugs (such as `MIN(id)` with hardcoded IDs where `COUNT(*)` was intended).
