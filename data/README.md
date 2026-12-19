# Data

No dataset files are redistributed in this release (licences vary by source). Fetch them as
described below and place them under `data/` (or point `SANJAYA_ROOT` at a directory with the
same layout). All scripts identify a problem by `problem_id = sha1(problem_text)[:16]`.

## 1. Official challenge data (AIMO Interpretability Challenge, Hugging Face org `aimo-interp`)

| Dataset | Used for | Expected local file |
|---|---|---|
| [`aimo-interp/train-main-v2`](https://huggingface.co/datasets/aimo-interp/train-main-v2) | official labels (`model_id, reasoning_effort, problem, is_robust, max_drop`; 94 rows, 80 labelled) | `data/train-main-v2.parquet` |
| [`aimo-interp/augmented-sample-math-agg`](https://huggingface.co/datasets/aimo-interp/augmented-sample-math-agg) | extra problems for forward-pass feature extraction only (`cd_probe/extract.py`; not used as labels) | `data/augmented-sample-math-agg.parquet` |
| [`aimo-interp/val-sample`](https://huggingface.co/datasets/aimo-interp/val-sample) | contract check with the starter kit's `scripts/run_local.py` (shipped inside the starter kit as `data/val-sample`) | starter kit |

```python
from datasets import load_dataset
load_dataset("aimo-interp/train-main-v2", split="train").to_parquet("data/train-main-v2.parquet")
load_dataset("aimo-interp/augmented-sample-math-agg", split="train").to_parquet("data/augmented-sample-math-agg.parquet")
```

## 2. Public problem pool (reasoning-length targets, Stage 2 replication)

`data/problem_pool.parquet` has columns `problem_id, problem, answer, source, year` (2,923 problems).
The `source` column takes these values (count in the pool in parentheses):

| `source` value | Hugging Face dataset | Notes |
|---|---|---|
| `KbsdJames-Omni-MATH` (1470) | [`KbsdJames/Omni-MATH`](https://huggingface.co/datasets/KbsdJames/Omni-MATH) | |
| `gneubig-aime-1983-2024` (931) | [`gneubig/aime-1983-2024`](https://huggingface.co/datasets/gneubig/aime-1983-2024) | |
| `Hothan-OlympiadBench-en-COMP` (339) | [`Hothan/OlympiadBench`](https://huggingface.co/datasets/Hothan/OlympiadBench) | English, competition, text-only maths subset |
| `aimo-validation-amc` (83) | [`AI-MO/aimo-validation-amc`](https://huggingface.co/datasets/AI-MO/aimo-validation-amc) | |
| `MathArena-hmmt-feb-2025` (30) | [`MathArena/hmmt_feb_2025`](https://huggingface.co/datasets/MathArena/hmmt_feb_2025) | |
| `opencompass-AIME2025` (26) | [`opencompass/AIME2025`](https://huggingface.co/datasets/opencompass/AIME2025) | |
| `aimo-validation-aime` (25) | [`AI-MO/aimo-validation-aime`](https://huggingface.co/datasets/AI-MO/aimo-validation-aime) | |
| `MathArena-aime-2025` (6) | [`MathArena/aime_2025`](https://huggingface.co/datasets/MathArena/aime_2025) | also used for reference-answer matching |
| `PraMamba-AIMO-2-Reference` (5) | [`PraMamba/AIMO-2_Reference`](https://huggingface.co/datasets/PraMamba/AIMO-2_Reference) | also used for reference-answer matching |
| `vinoku89-aimo3-ref-val` (5) | [`vinoku89/aimo3-ref-val`](https://huggingface.co/datasets/vinoku89/aimo3-ref-val) | also used for reference-answer matching |
| `Maxwell-Jia-AIME-2024` (3) | [`Maxwell-Jia/AIME_2024`](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024) | |

Dataset revisions in the authors' local Hugging Face cache (the revision downloaded when the pool
was built; verify before relying on them):

| Dataset | Revision |
|---|---|
| Hothan/OlympiadBench | `91184b52131e7fc9455fef848035173aea8cc01a` |
| KbsdJames/Omni-MATH | `40ba231d8f16e29ecd40e6407e2c8640145a8f62` |
| Maxwell-Jia/AIME_2024 | `8d88b2876a82a080e2f172cc9b25d0d9d2cb4792` |
| PraMamba/AIMO-2_Reference | `303530305dded1553145414d4b8d3ab29a3a80f2` |
| gneubig/aime-1983-2024 | `5d610df981dec508dd93d0a16333a029ac1739d8` |
| opencompass/AIME2025 | `a6ad95f611d72cf628a80b58bd0432ef6638f958` |
| vinoku89/aimo3-ref-val | `ce7a50c0adbd74e874c0a145dd6b2f4a26afa6af` |
| AI-MO/aimo-validation-amc | `69d78a4a2c840e82d69af6bc742bda09005f6316` |
| AI-MO/aimo-validation-aime | `13f9e12f613e720c2a2b2f345dd04b998a29494d` |
| MathArena/hmmt_feb_2025 | `6fdc4277120810ff75aa22d2d5489b91f7a262a1` |
| MathArena/aime_2025 | `c94da77eb22bbd6439e62a323bec18493a421302` |

> The pool was assembled interactively (download, normalisation, de-duplication); no script was kept.
> `problem_ids.csv` lists every pool problem's id (`sha1(problem text)[:16]`), source and year, and flags
> membership of the official36, pool120 and pool300 subsets, so the exact problems can be recovered from
> the public sources.

## 3. Files the scripts expect

Inputs (built from the datasets above):

| Path | Columns | Produced by |
|---|---|---|
| `data/gen_inputs/official36.parquet` | `problem_id, text, variant` | the 36 distinct official problems of train-main-v2 |
| `data/gen_inputs/pool120.parquet` | `problem_id, text, variant` | 120 pool problems (Stage 1 length targets) |
| `data/gen_inputs/pool300.parquet` | `problem_id, text, variant, answer, source, year` | 304 pool problems (superset of pool120) |
| `data/gen_inputs/pool300_problems.parquet` | `problem_id, problem` | same 304, for `CD_PROBLEMS_PATH` |
| `data/train_main_answers.parquet` | `problem, problem_id, answer, source_dataset, match_score` | reference answers by fuzzy matching to the public sources |
| `data/train_main_answers_v2.parquet` | + `answer_source, gptoss_agreement` | `bedrock/solve_unmatched.py` (5-of-8 gpt-oss-120b majority for unmatched problems) |

Generated (not shipped; reproduce with the steps in the top-level README):

| Path | Produced by |
|---|---|
| `artifacts/gen/<run>/<model>/generations.jsonl` | `jobs/src_vllm/gen.py` |
| `artifacts/gen/{official36,stage1,stage1sky,stage1sky_pool}_scored.parquet` | `labels/score_generations.py` |
| `artifacts/gptoss_lengths/calls.jsonl` | `bedrock/gptoss_lengths.py` |
| `artifacts/bedrock_gptoss/{calls.jsonl,summary.parquet}` | `bedrock/gptoss_perturb_eval.py` |
| `artifacts/perturbations/*.jsonl` | `bedrock/generate_perturbations.py` |
| `artifacts/cd_probe/<model>/vectors.npz` (official + augmented problems) | `cd_probe/extract.py` |
| `artifacts/cd_pool300/<model>/vectors.npz` (pool problems) | `cd_probe/extract.py` with `CD_PROBLEMS_PATH` |
| `artifacts/cd_gptoss/openai__gpt-oss-120b/vectors.npz` (3 efforts, bf16) | `cd_probe/extract.py` with `CD_MODELS=openai/gpt-oss-120b`, `CD_EFFORTS` |
| `artifacts/gen/stage2_*_{scored,labels}.parquet` | `labels/build_stage2.py`, `labels/score_generations.py`, `labels/stage2_labels.py` |
