# MLX LoRA Text-to-SQL — Apple Silicon Engineering Lab Report

> *Built as an ablation and engineering extension on top of [`sciences44/mlx-lora-finetune`](https://github.com/sciences44/mlx-lora-finetune) (used as the upstream `v0` starting baseline).*

Local LoRA fine-tuning, controlled ablations, and SQLite execution benchmarking for **Text-to-SQL** on Apple Silicon using `mlx` / `mlx_lm==0.30.7` and `transformers==5.2.0` (`uv` managed).

- **Hardware:** MacBook Pro, Apple M3 Pro (36 GB unified memory)
- **Task:** Given a SQL schema (plus optional sample `INSERT` rows) and natural language question, generate an executable SQL query.
- **Dataset:** [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (standard `data/` split and SQLite-verified zero-leakage `data_v2/` + frozen `data/test_hard.jsonl`).

## Headline Results

| Stage | Model & Setup | Bench-Std Exec (All / Non-Vacuous) | Bench-Std SQLite Runs | Bench-Hard Exec (`n=200` Non-Vacuous) |
|---|---|---:|---:|---:|
| Untouched Base | `Qwen3.5-0.8B-OptiQ-4bit` (`\nA: `) | 0/130 (0.0%) / 0/111 (0.0%) | 0/130 (0.0%) | — |
| Upstream `v0` | `0.8B`, `data/`, `\nA: ` | 77/130 (59.2%) / 62/111 (55.9%) | 110/130 (84.6%) | 63/200 (31.5%) |
| **Final `v5` (`notrail`)** | **`Qwen3.5-2B-OptiQ-4bit`, `data_v2/`, `\nA:`** | **99/130 (76.2%) / 85/111 (76.6%)** | **128/130 (98.5%)** | **97/200 (48.5%)** |

*(Bench-Std = `data/test.jsonl` first 200 rows: `130` SQLite-executable gold `SELECT`/`WITH` queries, `111` non-vacuous. Bench-Hard = [`data/test_hard.jsonl`](data/test_hard.jsonl): `200` strictly SQLite-verified, non-vacuous complex queries.)*

---

## Key Engineering Findings

1. **Upstream reproducibility fixes**
   - Fixed stale HuggingFace model IDs (`-4bit-OptiQ` → `-OptiQ-4bit`) and a stray leading quote on `MODEL=` in [`scripts/train.sh`](scripts/train.sh).
   - `mlx_lm==0.30.7`'s `CompletionsDataset.process` crashes (`UndefinedError: dict object has no element 0`) because it passes `messages[0]` instead of `[messages[0]]` to `apply_chat_template`. [`scripts/train_masked.py`](scripts/train_masked.py) patches `CompletionsDataset.process` in memory for raw non-chat prompt masking without touching `.venv/`.

2. **Real SQLite execution evaluation vs. character exact match**
   - [`scripts/eval_sqlite.py`](scripts/eval_sqlite.py) executes both gold and predicted SQL inside an in-memory SQLite database (`0.5s` timeout, MySQL DDL modifier sanitization, multiset comparison unless `ORDER BY` is present).
   - On `v0`, legacy exact string match on the 130 gold-executable queries was `48/130 (36.9%)`, whereas SQLite execution match was `77/130 (59.2%)` — exposing **+22.3pp exact-match false negatives** (valid aliases, `JOIN` vs `INNER JOIN`, column ordering). Conversely, `eval_sqlite.py` also exposes syntax/schema failures among queries scored `"SQL"` by prefix check, as well as `19/130 (14.6%)` vacuous gold results (`[]` or `[(None,)]`) in `data/test.jsonl`.

3. **BPE trailing-space tokenization bug (`"\nA: "` vs `"\nA:"`)**
   - Qwen3.5's BPE tokenizer merges leading spaces into SQL keywords while keeping standalone space token `220` before bare digits:
     - `'Q: test?\nA: SELECT COUNT(*)'` → `[..., (32, 'A'), (25, ':'), (18519, ' SELECT'), ...]`
     - `'Q: test?\nA: 1'` → `[..., (32, 'A'), (25, ':'), (220, ' '), (16, '1')]`
     - `'Q: test?\nA: '` → `[..., (32, 'A'), (25, ':'), (220, ' ')]`
   - Ending inference prompts with `"\nA: "` forced token `220` (`' '`), steering the model toward bare numbers (`1`, `400`, `1200`). Adding `--no-trailing-space` (`"\nA:"`) to [`scripts/evaluate.py`](scripts/evaluate.py) dropped `pred_not_select` to **`0/200`** across all 7 models (`100.0%` SQL rate).
   - Re-scoring all earlier ablations prevented false conclusions: `v3_r16` (`44.6% → 72.3%`) and `v4` (`40.8% → 72.3%`) only appeared to regress under `"\nA: "` because token `220` amplified their non-SQL leaks.

4. **Zero-leakage SQLite-verified multi-complexity curation (`data_v2/` + `Bench-Hard`)**
   - [`scripts/prepare_data_v2.py`](scripts/prepare_data_v2.py) curates `5,000` train / `500` valid rows across 6 complexities (`basic SQL` 1500/150, `single join` 1000/100, `aggregation` 1000/100, `subqueries` 600/60, `multiple_joins` 500/50, `window functions` 400/40) and a frozen 200-row non-vacuous [`data/test_hard.jsonl`](data/test_hard.jsonl), verifying `<=512` tokens (`max=444/466/413`, `0` training truncations) and zero normalized `(sql_context, sql_prompt)` or `sql` leakage across all splits.
   - Under `--no-trailing-space`, `v2` (`0.8B`) gains **+12.5pp** over `v0` on Bench-Hard (`31.5% → 44.0%`) and **+4.5pp** non-vacuous on Bench-Std (`67.6% → 72.1%`). Scaling to `2B` (`v5`) lifts Bench-Hard to **48.5%** (`+17.0pp` over `v0`), though `window functions` remain an open bottleneck at `10.0%–16.7%`.

5. **4-bit LoRA fusing re-quantization trade-off**
   - Running `mlx_lm fuse` with default `dequantize=False` dequantizes 4-bit base weights, adds `scale * (lora_b.T @ lora_a.T)`, and re-quantizes back to 4-bit (`nn.QuantizedLinear.from_linear`).
   - The resulting `1.4G` standalone model (`models/qwen3.5-2b-text2sql-fused`) runs **25.5% faster** (`0.64s/ex` vs `0.86s/ex` with runtime adapter), at a cost of **-6.2pp all / -4.5pp non-vacuous** Bench-Std accuracy (`76.2%/76.6% → 70.0%/72.1%`; `123/200` byte-identical generated queries).

---

## Controlled Experiment Tables

All training runs used `iters=600`, `batch_size=2`, `num_layers=16`, `max_seq_length=512`, `--grad-checkpoint`, `seed=0`, `lora_parameters.scale=20.0` (`dropout=0.0`). In `mlx_lm`, `scale` multiplies `(x @ A) @ B` directly without dividing by `rank`.

### 1. Bench-Std (`data/test.jsonl`: 130 Gold-Exec / 111 Non-Vacuous)

| Run | Model | Data | Key Variable | Trainable Params | Peak RAM | Default `\nA: ` Exec (All / Non-Vac / Runs / `pns` / Lat) | Fixed `\nA:` (`--no-trailing-space`) Exec (All / Non-Vac / Runs / `pns` / Lat) |
|---|---|---|---|---:|---:|---|---|
| `Baseline` | 0.8B | — | Untouched base | — | — | 0/130 (0.0%) / 0/111 (0.0%) / 0.0% / 130 / 1.79s | — |
| `v0` | 0.8B | `data/` | Unmasked `r=8`, `lr=1e-5` | 3.608M (0.479%) | 12.056 GB | 77/130 (59.2%) / 62/111 (55.9%) / 84.6% / 10 / 0.42s | 90/130 (69.2%) / 75/111 (67.6%) / 94.6% / 0 / 0.45s |
| `v1` | 0.8B | `data_masked/` | `--mask-prompt` | 3.608M (0.479%) | 12.056 GB | 68/130 (52.3%) / 53/111 (47.7%) / 76.2% / 20 / 0.41s | 87/130 (66.9%) / 72/111 (64.9%) / 91.5% / 0 / 0.45s |
| `v2` | 0.8B | `data_v2/` | Curated data (`r=8`, `1e-5`) | 3.608M (0.479%) | 10.628 GB | 69/130 (53.1%) / 55/111 (49.5%) / 70.8% / 27 / 0.53s | 94/130 (72.3%) / 80/111 (72.1%) / 93.8% / 0 / 0.43s |
| `v3_r4` | 0.8B | `data_v2/` | Rank [`r=4`](configs/v3_r4.yaml) | 1.804M (0.240%) | 10.633 GB | 62/130 (47.7%) / 48/111 (43.2%) / 64.6% / 35 / 0.40s | 92/130 (70.8%) / 77/111 (69.4%) / 91.5% / 0 / 0.45s |
| `v3_r16` | 0.8B | `data_v2/` | Rank [`r=16`](configs/v3_r16.yaml) | 7.215M (0.959%) | 10.718 GB | 58/130 (44.6%) / 45/111 (40.5%) / 64.6% / 36 / 0.43s | 94/130 (72.3%) / 81/111 (73.0%) / 91.5% / 0 / 0.49s |
| `v4` | 0.8B | `data_v2/` | [`5e-5→5e-6` cosine](configs/v4_lr5e5_cosine.yaml) | 3.608M (0.479%) | 10.662 GB | 53/130 (40.8%) / 42/111 (37.8%) / 55.4% / 47 / 0.42s | 94/130 (72.3%) / 80/111 (72.1%) / 91.5% / 0 / 0.44s |
| **`v5`** | **2B** | `data_v2/` | **Model scale `2B` (`r=8`, `1e-5`)** | **5.606M (0.298%)** | **11.666 GB** | **84/130 (64.6%) / 70/111 (63.1%) / 84.6% / 18 / 0.80s** | **99/130 (76.2%) / 85/111 (76.6%) / 98.5% / 0 / 0.86s** |
| `v5-fused` | 2B | `data_v2/` | 4-bit quantized fused (`1.4G`) | — | — | — | 91/130 (70.0%) / 80/111 (72.1%) / 96.9% / 0 / **0.64s** |

*(Column `pns` = `pred_not_select`, predictions failing to start with `SELECT`/`WITH` on the 130 gold-executable queries.)*

### 2. Bench-Hard (`data/test_hard.jsonl`: 200 Non-Vacuous Complex Queries)

| Complexity | `n` | `v0` (`\nA: ` / `\nA:`) | `v2` (`\nA: ` / `\nA:`) | **`v5` 2B (`\nA: ` / `\nA:`)** |
|---|---:|---:|---:|---:|
| `aggregation` | 60 | 25/60 (41.7%) / 26/60 (43.3%) | 35/60 (58.3%) / 34/60 (56.7%) | 38/60 (63.3%) / **39/60 (65.0%)** |
| `subqueries` | 60 | 21/60 (35.0%) / 23/60 (38.3%) | 19/60 (31.7%) / 28/60 (46.7%) | 26/60 (43.3%) / **31/60 (51.7%)** |
| `multiple_joins` | 50 | 13/50 (26.0%) / 11/50 (22.0%) | 20/50 (40.0%) / 21/50 (42.0%) | 23/50 (46.0%) / **24/50 (48.0%)** |
| `window functions` | 30 | 4/30 (13.3%) / 3/30 (10.0%) | **5/30 (16.7%) / 5/30 (16.7%)** | 4/30 (13.3%) / 3/30 (10.0%) |
| **TOTAL** | **200** | **63/200 (31.5%) / 63/200 (31.5%)** | **79/200 (39.5%) / 88/200 (44.0%)** | **91/200 (45.5%) / 97/200 (48.5%)** |

---

## Reproduce in 5 Commands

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
# Optional standalone fuse:
# uv run python -m mlx_lm fuse --model mlx-community/Qwen3.5-2B-OptiQ-4bit --adapter-path adapters-v5-2b --save-path models/qwen3.5-2b-text2sql-fused
```

---

## Limitations & Next Steps

- **Single-DB execution false positives:** Many synthetic schemas include only 1–3 sample `INSERT` rows, allowing under-constrained predictions (e.g., omitted `WHERE` clauses) to pass SQLite result equality. Multi-DB test-suite fuzzing (running queries over multiple generated database states) is the natural next step for stricter eval.
- **`window functions` bottleneck:** Even `v5` (2B) reaches only `10.0%–16.7%` on `window functions` (vs `65.0%` on `aggregation`), often dropping `RANK() OVER (...)` in favor of `ORDER BY ... DESC`. Targeted upsampling of window-function examples or scaling to a 7B/8B base model should address this.
- **Serving vs. fusing trade-off:** Re-quantized 4-bit fusing speeds up inference by 25.5% (`0.64s/ex`) in a `1.4G` directory at a `-4.5pp` non-vacuous accuracy cost; benchmarking `mlx_lm fuse --dequantize` (fp16 merged weights) vs. serving quantized base + `adapters-v5-2b` would resolve whether fp16 fusing recovers full adapter parity.
- **Dataset dialect & label noise:** `37/200` gold queries in `data/test.jsonl` use non-SQLite functions/dialects (e.g., `DATE_SUB`, `ILIKE`), `27/200` are non-`SELECT` DDL/DML, and raw `data/train.jsonl` contains occasional synthetic label bugs (such as `MIN(id)` with hardcoded IDs where `COUNT(*)` was intended).
