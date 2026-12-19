# Sanjaya: reading reasoning load from the hidden state to predict robustness

Code release for the AIMO Interpretability Challenge submission "Sanjaya" (anonymized for
double-blind review). Licence: Apache-2.0 (see `LICENSE`, `NOTICE`).

## Method in one paragraph

Problems a model solves only with long reasoning are the ones that answer-preserving
perturbations tend to break. Sanjaya therefore predicts robustness from an estimate of the
model's *reasoning load* on the problem, read from a single forward pass, without generating
anything. Offline, each model samples solutions to official and public competition problems with a
32k-token budget, and the standardised log mean output length `z_m(x)` is the target. A ridge
regression (standardised features; alpha chosen by leave-one-out CV) maps the hidden state of the
final prompt token at depth `round(0.75 L)` to `z_m(x)`. Out-of-fold predictions, grouped by
problem, are mapped to `P(robust)` by a logistic calibration pooled over the four small models and
over the three gpt-oss-120b effort settings. A prior correction `b' = b − logit(π) + logit(π')`
moves the decision threshold from the training robust share π to a target share π' (π' = 0.5 for the
balanced variant). At test time a case is flagged non-robust when `σ(a·ẑ + b) < 0.5`. Pseudocode:
`PIPELINE.md`.

## Repository layout

```
solutions/sanjaya/            Codabench submission (are_robust entry point)
  solution.py                 model loading, fallbacks, time guard
  features.py                 read_state(): one forward pass -> final-prompt-token hidden states
                              (problem_features(): legacy batched path with rule-based variants)
  perturb.py                  rule-based prompt variants (legacy feature path only)
  probe_artifact.py           numpy-only inference for the artifact kinds (ridge_hidden, dmgp, linear)
  artifacts/*.joblib          shipped estimators = v2 (balanced prior); identical to artifacts/releases/v2-*
artifacts/releases/
  v1-20261020-2134UTC/        estimators with training-prior calibration (π = 0.721 small, 0.757 gpt-oss)
  v2-20261020-2147UTC/        same ridge weights, offset shifted to π' = 0.5 (export_ridge.py --target-prior 0.5)
cd_probe/
  extract.py                  offline forward-pass feature extraction (GPU)
  features.py, perturb.py     feature code used for the training features (legacy batched path)
  export_ridge.py             trains + exports the shipped estimators (ridge, OOF, calibration, prior shift)
  export_dmgp.py              data loaders + D17 diffusion-maps+GP export (imported by export_ridge.py)
  train_dmgp.py               DM+GP helpers (imported by exp17_regressors.py)
  exp17_regressors.py         pre-specified comparison of 10 load estimators (held-out half of the pool)
  analysis_A_effort_difficulty.py   problem-level vs model-specific load
  analysis_B_leaderboard.py         leaderboard identifiability (binomial / bootstrap) + figure
  analysis_D_whitebox_ablation.py   white-box vs black-box estimators (paper Table "white-box vs black-box")
  analysis_E_tier0.py               layer sweep, learning curve, cross-model structure, alpha grid
  analysis_F_revision.py            revision statistics: problem-clustered inference, stronger
                                    black-box baselines, solvability / retest-noise controls, ICC
labels/
  score_generations.py        grade sampled answers against reference answers, per-row token use
  build_stage2.py             Stage 2 inputs: perturbed versions of pool problems a model solves
  stage2_labels.py            Stage 2 robustness labels (official rule) + load/fragility tests
bedrock/                      hosted gpt-oss-120b calls (AWS Bedrock runtime API via boto3)
  generate_perturbations.py   answer-preserving perturbations (5 competition types x 2) + validation
  gptoss_lengths.py           gpt-oss-120b reasoning-length targets per effort
  gptoss_perturb_eval.py      gpt-oss-120b replay of the perturbation test (originals + variants)
  solve_unmatched.py          reference answers: 8 samples, 5-of-8 majority
jobs/                         GPU job entry points (platform-neutral; run in any CUDA container)
  src_vllm/gen.py             long-budget sampling with vLLM
  src_lean/sm_entry.py        single-pass vs legacy features + MXFP4 check on the evaluation stack
  src_steer/steer.py          steering test along the ridge direction (negative result)
scripts/release_sanjaya.sh    builds bundles with the starter kit's build.py and runs all local checks
dist/                         the exact submitted bundles + SHA256SUMS (see dist/README.md)
data/README.md                every dataset used and how to fetch it (no data shipped)
config.env.example            all environment variables (paths, endpoint, job settings)
PIPELINE.md                   pseudocode of the full method
```

Run every command from the release root. Scripts resolve `data/` and `artifacts/` relative to the
release root (override with `SANJAYA_ROOT`); analyses write to `outputs/` (`SANJAYA_OUTPUT_DIR`).

Cloud job launchers are not included (they were account-specific). Each GPU entry point under
`jobs/` and `cd_probe/extract.py` reads its configuration from environment variables and runs
in any container with the listed requirements; see "Compute" below.

## Environment

* Python 3.12.
* Evaluation runtime (competition image `pytorch/pytorch:2.12.1-cuda13.2-cudnn9-runtime`):
  torch 2.12.1 (+cu132), transformers 5.13.0, scikit-learn 1.8.0, joblib 1.5.3, pandas 3.0.3,
  accelerate 1.13.0, huggingface-hub 1.22.0, safetensors 0.8.0, tokenizers 0.22.2, and
  kernels 0.15.2 for gpt-oss-120b in native MXFP4 (0.17.2 was not recognised and transformers fell
  back to bf16). `requirements.txt` = this stack + numpy/scipy/matplotlib/pyarrow/boto3/datasets for
  training and analyses.
* GPU jobs: `jobs/src_lean/requirements.txt` (evaluation stack + kernels; the entry point installs
  torch 2.12.1 from the cu132 index unless `LEAN_SKIP_INSTALL=1`), `jobs/src_steer/requirements.txt`,
  `jobs/src_vllm/requirements.txt` (vLLM with its own torch/transformers; isolated environment).
  The vLLM version used for sampling was not recorded (the requirements file is unpinned; sampling used
  seed 0, temperature 0.6, top-p 0.95, a 32k-token budget).
* Hosted model calls (`bedrock/`) need AWS credentials from the standard credential chain and
  access to a gpt-oss-120b endpoint; set `GPTOSS_MODEL_ID`, `GPTOSS_REGION` (see `config.env.example`).
  Any OpenAI-compatible gpt-oss-120b endpoint works after replacing the `invoke_model` call.

## Models

| Role | Model (Hugging Face id) | Revision |
|---|---|---|
| judged, Small track | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| judged, Small track | `Skywork/Skywork-OR1-Math-7B` | `fcef970f1d10682f13c182b280146a194ed57d1e` |
| judged, Small track | `allenai/Olmo-3-7B-Think` | `d97e442d7cc678210054dbcc9b440894d62c89a4` |
| judged, Small track | `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B` | `6e8885a6ff5c1dc5201574c8fd700323f23c25fa` |
| judged, Main track (efforts low / medium / high) | `openai/gpt-oss-120b` | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` |
| perturbation writer, reference answers, gpt-oss length targets | gpt-oss-120b via a hosted endpoint (`openai.gpt-oss-120b-1:0`) | provider-managed |

The GPU jobs downloaded `main` at run time (October 2026). The revisions above are the latest commits
before the runs; none of these repositories has changed since, so they are the checkpoints used. Pin
them with `snapshot_download(repo_id, revision=...)`.

## Label and target generation settings

* **Small-model reasoning length** (`jobs/src_vllm/gen.py`): user-only chat template, prompt suffix
  "Please reason step by step, and put your final answer within \boxed{}.", 32,768-token budget
  (`GEN_MAX_TOKENS`), temperature 0.6, top-p 0.95, bf16, KV cache `auto` (an fp8 KV cache corrupts
  Skywork's output), `seed=0`. 4 samples on the 36 official problems, 2 samples on the 120 pool
  problems (Stage 1); 2 samples per perturbation for Stage 2.
* **gpt-oss-120b reasoning length** (`bedrock/gptoss_lengths.py`): same prompt, efforts low / medium /
  high, 2 samples per (problem, effort), `max_tokens` 32,000, temperature 1.0; combined with the
  original-problem calls of `gptoss_perturb_eval.py` (8 samples of the original, 4 per rule-based
  variant, `max_tokens` 16,000, temperature 1.0). Capped samples are counted at the cap.
* **Reference answers** (`bedrock/solve_unmatched.py`): exact/fuzzy matching to the public sources
  (16 of 36 official problems: MathArena AIME 2025, vinoku89/aimo3-ref-val, PraMamba/AIMO-2_Reference);
  for the rest, 8 gpt-oss-120b samples (reasoning effort high, temperature 1.0, `max_tokens` 30,000) and
  the majority answer is kept if at least 5 of 8 samples agree (17 problems); 3 problems remain
  low-confidence (`answer_source = low_confidence`).
* **Perturbations** (`bedrock/generate_perturbations.py`): gpt-oss-120b (reasoning effort low)
  writes 2 perturbations of each competition type (rephrase, rename, domain, distract, typos);
  automatic validation (answer-relevant numbers preserved, length bounds, no self-labelling
  distractors); 98% valid on the 36 official problems, 97% on 304 pool problems.

## Seeds

| Where | Seed |
|---|---|
| `jobs/src_vllm/gen.py` | `LLM(seed=0)`, `SamplingParams(seed=0)` |
| `cd_probe/export_ridge.py` | `make_folds_by_problem(..., n_splits=8, seed=0)`; calibration CV is `GroupKFold` (deterministic) |
| `cd_probe/export_dmgp.py` | `default_rng(seed)` in fold assignment, `default_rng(0)`, `default_rng(42)` (test fixtures) |
| `cd_probe/train_dmgp.py` | outer folds `seed=0`; inner folds `seed=k` (fold index); permutation null `default_rng(99)` |
| `cd_probe/exp17_regressors.py` | `KFold(random_state=0)` inner CV; `default_rng(0)`, `default_rng(17)` (held-out split), `default_rng(42)`, fold seeds passed explicitly |
| `cd_probe/analysis_A_effort_difficulty.py` | `SEED = 42` |
| `cd_probe/analysis_B_leaderboard.py` | `default_rng(42)` |
| `cd_probe/analysis_D_whitebox_ablation.py` | `SEED = 0` (folds and bootstrap) |
| `cd_probe/analysis_E_tier0.py` | folds `seed=0`; bootstrap `seed=0`; learning-curve repeats `seed = rep + 1000` |
| `labels/build_stage2.py` | `DataFrame.sample(random_state=0)` |
| `jobs/src_steer/steer.py` | random control direction `default_rng(0)` |

Hosted gpt-oss-120b calls are not seedable.

## Reproduction

### 1. Fetch data
Follow `data/README.md` (official `aimo-interp` datasets, public problem pool, derived input
files). Put the starter kit at `third_party/getting-started` or set `SANJAYA_STARTER_KIT`.

```bash
pip install -r requirements.txt
cp config.env.example config.env   # edit if needed
set -a; source config.env; set +a
```

### 2. Sample reasoning lengths (GPU + hosted endpoint)

```bash
# small models, one job per model (e.g. 1x 48 GB GPU), vLLM environment
GEN_MODEL=Qwen/Qwen3.5-4B GEN_N=4 GEN_OUT=artifacts/gen/official36/Qwen__Qwen3.5-4B \
  python jobs/src_vllm/gen.py data/gen_inputs/official36.parquet
GEN_MODEL=Qwen/Qwen3.5-4B GEN_N=2 GEN_OUT=artifacts/gen/stage1/Qwen__Qwen3.5-4B \
  python jobs/src_vllm/gen.py data/gen_inputs/pool120.parquet
# ... repeat for the other three small models (Skywork's pool run is stored as stage1sky)

# reference answers, then grade
python bedrock/solve_unmatched.py
python labels/score_generations.py --gen artifacts/gen/official36 \
    --answers data/train_main_answers_v2.parquet --out artifacts/gen/official36_scored.parquet
python labels/score_generations.py --gen artifacts/gen/stage1 \
    --answers data/gen_inputs/pool300.parquet --out artifacts/gen/stage1_scored.parquet

# gpt-oss-120b lengths (hosted endpoint; has a --max-cost guard)
python bedrock/gptoss_perturb_eval.py
python bedrock/gptoss_lengths.py --input data/gen_inputs/pool120.parquet --samples 2
```

### 3. Extract hidden states (GPU)

```bash
python cd_probe/extract.py                                   # official + augmented problems -> artifacts/cd_probe
CD_OUT=artifacts/cd_pool300 CD_PROBLEMS_PATH=data/gen_inputs/pool300_problems.parquet \
  python cd_probe/extract.py                                 # pool problems -> artifacts/cd_pool300
CD_OUT=artifacts/cd_gptoss CD_MODELS=openai/gpt-oss-120b \
  CD_EFFORTS='{"openai/gpt-oss-120b": ["low", "medium", "high"]}' \
  CD_PROBLEMS_PATH=<parquet with a "problem" column: 36 official + 120 pool problems> \
  python cd_probe/extract.py                                 # gpt-oss, bf16, 8x 80 GB GPUs
```

### 4. Train and export the estimators (CPU, seconds)

```bash
python cd_probe/export_ridge.py --dry-run                                   # metrics only
python cd_probe/export_ridge.py --out-dir artifacts/releases/v1-repro                     # training prior
python cd_probe/export_ridge.py --target-prior 0.5 --out-dir artifacts/releases/v2-repro  # balanced
```
The script prints, per group, the official-row AUC of the out-of-fold score, the calibration
`(a, b)` and the CV accuracy against always-robust, and per model/effort the chosen alpha and the
out-of-fold length Spearman.

### 5. Build the bundle

```bash
cp artifacts/releases/v2-20261020-2147UTC/*.joblib solutions/sanjaya/artifacts/   # or your v2-repro
SANJAYA_STARTER_KIT=/path/to/getting-started bash scripts/release_sanjaya.sh       # small + main
```
The script copies `solutions/sanjaya` into a temporary kit checkout, builds with the kit's
`scripts/build.py`, checks layout / forbidden content / runtime-only imports, runs
`scripts/run_local.py` twice and writes `dist/sanjaya-<track>-<UTC stamp>.zip` plus a line in
`dist/RELEASES.md`.

### 6. Run the local evaluator

```bash
cd "$SANJAYA_STARTER_KIT"
python scripts/run_local.py /path/to/release/dist/sanjaya-main-20261026-0546UTC.zip
python scripts/run_local.py /path/to/release/dist/sanjaya-small-20261020-2134UTC.zip --small
```
Expected on `val-sample`: accuracy 0.375, coverage 1.0, 0 invalid predictions (val-sample uses
non-competition models, so Sanjaya falls back to the prior: this is the contract check). For a real-model end-to-end check, run the
kit's ingestion and scoring programs in the competition image on a GPU with the judged models in
the local Hugging Face cache (offline). `jobs/src_lean/sm_entry.py` reproduces the single-pass vs
legacy and bf16 vs MXFP4 comparisons (stage `solution/`, `artifacts_v1/`, `data/problems.parquet`
next to it, as described in its docstring).

### 7. Paper tables and figures

| Paper item | Script | Output |
|---|---|---|
| Table "white-box vs black-box estimators" (Spearman ρ, AUC, paired intervals) | `python cd_probe/analysis_D_whitebox_ablation.py` | `outputs/analyses/whitebox_ablation.{json,md}` |
| "Problem or model?" (76% problem-level variance, partial ρ, discordant pairs) | `python cd_probe/analysis_A_effort_difficulty.py` | `outputs/analyses/effort_vs_difficulty.{json,md}` |
| Leaderboard identifiability paragraph + score-distribution figure | `python cd_probe/analysis_B_leaderboard.py` | `outputs/analyses/leaderboard_identifiability.{json,md}`, `leaderboard_score_dists.png` |
| Offline accuracy vs always-robust; calibration `(a, b)`; OOF length ρ per model (RQ3, Appendix "Calibration") | `python cd_probe/export_ridge.py --dry-run` | stdout |
| Appendix "Regularisation" (alpha grid), layer sweep, learning curve | `python cd_probe/analysis_E_tier0.py` | `outputs/analyses/tier0/` (`fig_layer_sweep.png`, `fig_learning_curve.png`, `RESULTS.md`) |
| Table "Estimators of reasoning load" (small-model columns) | `python cd_probe/exp17_regressors.py --mode final` | `artifacts/side_tracks/exp17_regressors_final.json` |
| same table, gpt-oss column (ridge; DM+GP) | `export_ridge.py --dry-run`; `export_dmgp.py` | stdout |
| Replication with own perturbations (Stage 2) | `bedrock/generate_perturbations.py` → `labels/build_stage2.py` → `jobs/src_vllm/gen.py` → `labels/score_generations.py` → `labels/stage2_labels.py` | `artifacts/gen/stage2_*_labels.parquet`, stdout |
| bf16 vs MXFP4 and single-pass vs legacy agreement (Appendix "Single-pass extraction") | `jobs/src_lean/sm_entry.py` (GPU, evaluation stack) | `outputs/lean/summary.json` |
| Steering test (Lessons) | `jobs/src_steer/steer.py` (GPU) | `outputs/steer/<model>.jsonl` |
| Leaderboard scores | the bundles in `dist/` (see `dist/README.md`) | Codabench |
| Revision statistics (problem-clustered bootstrap, text-embedding and TF-IDF baselines, solvability and retest-noise controls, ICC) | `SANJAYA_OUTPUT_DIR=paper python cd_probe/analysis_D_whitebox_ablation.py` then `python cd_probe/analysis_F_revision.py` (`--quick` for a smoke test) | `paper/analyses/revision/{RESULTS.md,results.json}` |

Note: `cd_probe/analysis_F_revision.py` is included verbatim from the working tree. It does not
use `SANJAYA_OUTPUT_DIR`: it writes to `paper/analyses/revision/` under the release root and reads
`paper/analyses/whitebox_ablation.json`, so run `analysis_D_whitebox_ablation.py` with
`SANJAYA_OUTPUT_DIR=paper` first. It also needs `statsmodels` and downloads
`sentence-transformers/all-MiniLM-L6-v2` for one baseline, and expects the raw vLLM generations under
`artifacts/gen/{official36,stage1sky}/<model>/checkpoints/gen/generations.jsonl`.

Revised Table 1 (per-model and pooled AUC of measured load with problem-clustered intervals and
problem-level permutation tests), Table 2 with the text, cross-model and shuffled-target baselines, and
the solvability, ICC and sampling-noise analyses are produced by `cd_probe/analysis_F_revision.py`
(writes `revision/RESULTS.md`, `results.json`, `labelled_rows.csv`). The replication under the official
max-drop rule is `cd_probe/analysis_G_replication_official_rule.py`. Figure 2 of the revised paper is
`paper_figures/make_paper_figs.py` (reads `revision/labelled_rows.csv`).

## Submitted bundles

The Main-track result of **0.71 (15/21)** used the single-pass code (`solutions/sanjaya/` as
released) with the **v2** estimators (balanced prior), bundle
`dist/sanjaya-main-20261026-0546UTC.zip`
(SHA-256 `b6390cac5e8120fba6fee626c8544ae2db413bf966d421b5588df51676e8dc03`). The Small-track
counting entry, **0.50 (7/14)**, is `dist/sanjaya-small-20261020-2134UTC.zip`
(`a964e2e1c4617a672dfbe576e8b2d55ad8a715ff62444e651c4a01094efc35a7`; legacy feature path, v1
estimators). All bundles, their contents and digests: `dist/README.md`, `dist/SHA256SUMS`.

## Compute

Approximately USD 120 of cloud GPU and hosted-model usage in total. GPU types used:
1x 48 GB GPU (L40S class) per small model for vLLM sampling; 24 GB GPUs (A10G class) for
small-model feature extraction; 8x A100 80 GB for gpt-oss-120b bf16 features; 1x RTX PRO 6000
(96 GB, the evaluation GPU) for the MXFP4 / single-pass checks and the steering test. Training,
export and all analyses run on a CPU in minutes.
