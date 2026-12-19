"""Generate pseudo-reference answers for unmatched problems using AWS Bedrock GPT-OSS-120B."""

import json
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import os

import boto3
import pandas as pd

ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labels"))
from score_generations import normalize

# Configuration
BEDROCK_REGION = os.environ.get("GPTOSS_REGION") or os.environ.get("AWS_REGION") or "us-east-1"
MODEL_ID = os.environ.get("GPTOSS_MODEL_ID", "openai.gpt-oss-120b-1:0")
SAMPLES_PER_PROBLEM = 8
MAX_TOKENS = 30000
COST_PER_M_INPUT = 0.15
COST_PER_M_OUTPUT = 0.60
MAX_COST = 8.0

# Paths
DATA_FILE = ROOT / "data/train_main_answers.parquet"
OUTPUT_PARQUET = ROOT / "data/train_main_answers_v2.parquet"
SAMPLES_FILE = ROOT / "artifacts/solve_unmatched/samples.jsonl"


def extract_boxed_answer(text: str) -> str | None:
    """Extract the LAST \\boxed{...} from text, handling nested braces."""
    if not text:
        return None

    # Find all \boxed{ occurrences
    pattern = r"\\boxed\{([^}]*(?:\{[^}]*\}[^}]*)*)\}"
    matches = list(re.finditer(pattern, text))

    if not matches:
        return None

    # Get the last match
    last_match = matches[-1]
    answer = last_match.group(1)

    return answer if answer.strip() else None


def call_bedrock(problem: str, attempt: int = 0) -> dict | None:
    """Call Bedrock API with exponential backoff."""
    client = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)

    max_retries = 5
    base_delay = 1

    while attempt < max_retries:
        try:
            prompt = f"{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."

            body = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": MAX_TOKENS,
                "temperature": 1.0,
                "reasoning_effort": "high",
            }

            response = client.invoke_model(
                modelId=MODEL_ID,
                body=json.dumps(body),
            )

            response_body = json.loads(response["body"].read())
            content = response_body["choices"][0]["message"]["content"]

            # Extract usage
            usage = response_body.get("usage", {})

            return {
                "content": content,
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            }
        except Exception as e:
            error_name = type(e).__name__
            if error_name in ["ThrottlingException", "ServiceUnavailableException", "ModelErrorException"]:
                if attempt < max_retries - 1:
                    delay = base_delay * (2 ** attempt)
                    print(f"  Retry {attempt + 1}/{max_retries - 1} after {delay}s ({error_name})...")
                    time.sleep(delay)
                    attempt += 1
                    continue

            # Try without reasoning_effort and temperature
            if "reasoning_effort" in str(e) or "temperature" in str(e):
                try:
                    prompt = f"{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
                    body = {
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": MAX_TOKENS,
                    }
                    response = client.invoke_model(
                        modelId=MODEL_ID,
                        body=json.dumps(body),
                    )
                    response_body = json.loads(response["body"].read())
                    content = response_body["choices"][0]["message"]["content"]
                    usage = response_body.get("usage", {})
                    return {
                        "content": content,
                        "input_tokens": usage.get("prompt_tokens", 0),
                        "output_tokens": usage.get("completion_tokens", 0),
                    }
                except Exception as e2:
                    print(f"  Error (after fallback): {e2}")
                    return None

            print(f"  Error: {e}")
            return None

    print(f"  Max retries exceeded")
    return None


def solve_problem(problem_id: str, problem: str, sample_idx: int) -> dict | None:
    """Generate a single sample for a problem."""
    result = call_bedrock(problem)

    if result is None:
        return None

    content = result["content"]
    answer = extract_boxed_answer(content)
    normalized_answer = normalize(answer) if answer else None

    return {
        "problem_id": problem_id,
        "sample_idx": sample_idx,
        "answer": normalized_answer,
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
    }


def load_existing_samples() -> dict:
    """Load existing samples from JSONL file."""
    existing = {}
    if SAMPLES_FILE.exists():
        with open(SAMPLES_FILE, "r") as f:
            for line in f:
                rec = json.loads(line)
                key = (rec["problem_id"], rec["sample_idx"])
                existing[key] = rec
    return existing


def save_sample(sample: dict) -> None:
    """Append a sample to the JSONL file."""
    SAMPLES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SAMPLES_FILE, "a") as f:
        f.write(json.dumps(sample) + "\n")


def main(smoke_test: bool = False) -> None:
    """Main function to generate answers."""
    print("Loading data...")
    df = pd.read_parquet(DATA_FILE)

    # Find unmatched problems
    unmatched = df[df["answer"].isna()].copy()
    print(f"Found {len(unmatched)} unmatched problems")

    if smoke_test:
        # Only use first problem with 2 samples
        unmatched = unmatched.iloc[:1]
        samples_per_problem = 2
        print(f"Smoke test: using {len(unmatched)} problem(s) with {samples_per_problem} samples each")
    else:
        samples_per_problem = SAMPLES_PER_PROBLEM

    # Load existing samples
    existing_samples = load_existing_samples()
    print(f"Loaded {len(existing_samples)} existing samples")

    # Estimate cost
    total_input_tokens = 0
    total_output_tokens = 0

    # Generate samples
    unmatched_list = unmatched.to_dict("records")

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {}

        for record in unmatched_list:
            problem_id = record["problem_id"]
            problem = record["problem"]

            for sample_idx in range(samples_per_problem):
                key = (problem_id, sample_idx)

                if key in existing_samples:
                    print(f"Skipping {problem_id}[{sample_idx}] (already exists)")
                    sample = existing_samples[key]
                    total_input_tokens += sample.get("input_tokens", 0)
                    total_output_tokens += sample.get("output_tokens", 0)
                    continue

                print(f"Queuing {problem_id}[{sample_idx}]...")
                future = executor.submit(solve_problem, problem_id, problem, sample_idx)
                futures[future] = (problem_id, sample_idx)

        # Process results as they complete
        for future in as_completed(futures):
            problem_id, sample_idx = futures[future]
            try:
                sample = future.result()
                if sample:
                    save_sample(sample)
                    total_input_tokens += sample["input_tokens"]
                    total_output_tokens += sample["output_tokens"]
                    print(f"Saved {problem_id}[{sample_idx}]: {sample['answer']}")
                else:
                    print(f"Failed to solve {problem_id}[{sample_idx}]")
            except Exception as e:
                print(f"Exception for {problem_id}[{sample_idx}]: {e}")

    # Calculate cost
    estimated_cost = (total_input_tokens / 1_000_000) * COST_PER_M_INPUT + \
                     (total_output_tokens / 1_000_000) * COST_PER_M_OUTPUT

    print(f"\nTotal tokens: {total_input_tokens} input, {total_output_tokens} output")
    print(f"Estimated cost: ${estimated_cost:.4f}")

    if estimated_cost > MAX_COST:
        print(f"ERROR: Estimated cost ${estimated_cost:.4f} exceeds max ${MAX_COST}")
        sys.exit(1)

    # Load all samples and compute statistics
    print("\nComputing per-problem statistics...")
    all_samples = {}
    if SAMPLES_FILE.exists():
        with open(SAMPLES_FILE, "r") as f:
            for line in f:
                rec = json.loads(line)
                problem_id = rec["problem_id"]
                if problem_id not in all_samples:
                    all_samples[problem_id] = []
                all_samples[problem_id].append(rec["answer"])

    # Create results table
    results = []
    for problem_id, answers in sorted(all_samples.items()):
        non_null = [a for a in answers if a is not None]
        if non_null:
            majority = Counter(non_null).most_common(1)[0][0]
            agreement = len(non_null) / len(answers)
        else:
            majority = None
            agreement = 0.0

        results.append({
            "problem_id": problem_id,
            "majority_answer": majority,
            "agreement": agreement,
            "n_answered": len(non_null),
            "n_total": len(answers),
        })

    results_df = pd.DataFrame(results)
    print("\nPer-problem results:")
    print(results_df.to_string(index=False))

    # Create output parquet
    print(f"\nCreating {OUTPUT_PARQUET}...")
    output_df = df.copy()

    # For unmatched rows, fill in answers from majority vote
    sample_lookup = {}
    if SAMPLES_FILE.exists():
        with open(SAMPLES_FILE, "r") as f:
            for line in f:
                rec = json.loads(line)
                problem_id = rec["problem_id"]
                if problem_id not in sample_lookup:
                    sample_lookup[problem_id] = []
                sample_lookup[problem_id].append(rec["answer"])

    def fill_answer(row):
        if pd.notna(row["answer"]):
            return row["answer"], "matched", 1.0

        problem_id = row["problem_id"]
        if problem_id in sample_lookup:
            answers = sample_lookup[problem_id]
            non_null = [a for a in answers if a is not None]
            if non_null:
                majority = Counter(non_null).most_common(1)[0][0]
                agreement = len(non_null) / len(answers)
                if agreement >= 0.625:  # 5/8
                    return majority, "gptoss120b_majority", agreement

        return None, "none", 0.0

    output_df[["answer", "answer_source", "gptoss_agreement"]] = output_df.apply(
        lambda row: pd.Series(fill_answer(row)), axis=1
    )

    output_df.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"Wrote {len(output_df)} rows to {OUTPUT_PARQUET}")

    # Summary statistics
    confident_count = len(output_df[output_df["answer"].notna()])
    print(f"\nSummary:")
    print(f"  Rows with answers: {confident_count}/{len(output_df)}")
    print(f"  Rows with gptoss120b_majority answers: {len(output_df[output_df['answer_source'] == 'gptoss120b_majority'])}")
    print(f"  Total cost estimate: ${estimated_cost:.4f}")
    print(f"  Total input tokens: {total_input_tokens}")
    print(f"  Total output tokens: {total_output_tokens}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke test with 1 problem × 2 samples")
    args = parser.parse_args()

    main(smoke_test=args.smoke_test)
