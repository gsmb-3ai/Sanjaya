"""Generate answer-preserving perturbations of math problems via AWS Bedrock.

Uses openai.gpt-oss-120b-1:0 on Bedrock us-east-1 to produce five perturbation
types (rephrase, rename, domain, distract, typos) for each unique problem in a
parquet file.

Output files
------------
artifacts/perturbations/perturbations.jsonl   -- v1 (original run)
artifacts/perturbations/perturbations_v2.jsonl -- v2 (re-runs via --redo-*)

The v2 file contains ONLY records that were regenerated in that run.
To get the full effective dataset, merge: prefer v2 where a key exists in v2,
otherwise use v1.  The validity summary at the end of each run already does this.

Resumability
------------
Within a single run the output file is append-only keyed by
(problem_id, ptype, idx).  Existing keys in the current output file are skipped.
When --redo-* flags are used, v2 is the output; v1 is read only for reference
(to decide which items to re-run) but is never modified.

Usage::

    # Full fresh run (writes perturbations.jsonl):
    python bedrock/generate_perturbations.py

    # Re-run all invalid items from v1 plus all distract entries (writes v2):
    python bedrock/generate_perturbations.py --redo-invalid --redo-types distract

    # Arbitrary options:
    python bedrock/generate_perturbations.py [--parquet PATH] [--column COL]
                                             [--n N] [--workers W] [--smoke]
                                             [--redo-invalid]
                                             [--redo-types TYPE[,TYPE,...]]
                                             [--output PATH]

    --parquet      path to parquet file (default: data/train-main-v2.parquet)
    --column       problem text column  (default: problem)
    --n            perturbations per type per problem (default: 2)
    --workers      ThreadPoolExecutor concurrency (default: 8)
    --smoke        run 2 problems x 1 type x 1 index only (sanity check)
    --redo-invalid re-run items that were invalid in the v1 file
    --redo-types   comma-separated list of types to re-run regardless of validity
                   (e.g. "distract" or "domain,distract")
    --output       explicit output path (overrides the v1/v2 default logic)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
import pandas as pd
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(os.environ.get("SANJAYA_ROOT") or Path(__file__).resolve().parent.parent)
DEFAULT_PARQUET = REPO_ROOT / "data" / "train-main-v2.parquet"
DEFAULT_COLUMN = "problem"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "perturbations"
V1_PATH = ARTIFACTS_DIR / "perturbations.jsonl"
V2_PATH = ARTIFACTS_DIR / "perturbations_v2.jsonl"

MODEL_ID = os.environ.get("GPTOSS_MODEL_ID", "openai.gpt-oss-120b-1:0")  # hosted gpt-oss-120b endpoint id
REGION = os.environ.get("GPTOSS_REGION") or os.environ.get("AWS_REGION") or "us-east-1"

INPUT_COST_PER_TOKEN = 0.15 / 1_000_000   # $0.15 / 1M input tokens
OUTPUT_COST_PER_TOKEN = 0.60 / 1_000_000  # $0.60 / 1M output tokens
HARD_COST_LIMIT_USD = 10.0

PERTURBATION_TYPES = ["rephrase", "rename", "domain", "distract", "typos"]

# ---------------------------------------------------------------------------
# Ordinal / cardinal word → digit mapping for number-preservation check
# ---------------------------------------------------------------------------
WORD_TO_NUM: dict[str, str] = {
    # cardinals
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100", "thousand": "1000",
    "million": "1000000",
    # ordinals
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5",
    "sixth": "6", "seventh": "7", "eighth": "8", "ninth": "9", "tenth": "10",
    "eleventh": "11", "twelfth": "12", "thirteenth": "13", "fourteenth": "14",
    "fifteenth": "15", "sixteenth": "16", "seventeenth": "17",
    "eighteenth": "18", "nineteenth": "19", "twentieth": "20",
    "thirtieth": "30", "fortieth": "40", "fiftieth": "50",
    "sixtieth": "60", "seventieth": "70", "eightieth": "80",
    "ninetieth": "90", "hundredth": "100",
}

# Reverse map: digit string → set of word forms
_NUM_TO_WORDS: dict[str, set[str]] = {}
for _w, _n in WORD_TO_NUM.items():
    _NUM_TO_WORDS.setdefault(_n, set()).add(_w)


def num_present_in(n: str, perturbed: str, pert_nums: set[str]) -> bool:
    """Return True if number n appears in perturbed as a digit or word form."""
    if n in pert_nums:
        return True
    for word in _NUM_TO_WORDS.get(n, set()):
        if re.search(r"\b" + re.escape(word) + r"\b", perturbed, re.IGNORECASE):
            return True
    return False


# ---------------------------------------------------------------------------
# Distract self-labeling checker
# ---------------------------------------------------------------------------
# Patterns the model should NOT use to flag its own distractor
_DISTRACT_SELF_LABEL_PATTERNS = [
    r"\birrelevant\b",
    r"\bunrelated\b",
    r"\bnot needed\b",
    r"\bnot required\b",
    r"\bnote that this\b",
    r"\bdoes not affect\b",
    r"\bis not used\b",
    r"\bcan be ignored\b",
    r"\bthis does not\b",
    r"\bwhich does not\b",
    r"\bhas no bearing\b",
    r"\bnot relevant\b",
    r"\bunnecessary\b",
    r"\bextraneous\b",
]


def distract_self_labels(text: str) -> list[str]:
    """Return list of self-labeling phrases found in text (empty if clean)."""
    found = []
    for pat in _DISTRACT_SELF_LABEL_PATTERNS:
        if re.search(pat, text, re.IGNORECASE):
            found.append(pat.strip(r"\b").replace(r"\b", ""))
    return found


# ---------------------------------------------------------------------------
# Prompts per perturbation type
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a careful mathematical problem editor. "
    "Your task is to produce a modified version of a math problem according to specific instructions. "
    "You must preserve the mathematical content exactly: all numbers, quantities, mathematical "
    "relationships, and the answer must remain identical. "
    "Output ONLY the perturbed problem text, enclosed between <problem> and </problem> tags. "
    "Do not include any explanation, commentary, or other text outside the tags."
)

TYPE_INSTRUCTIONS: dict[str, str] = {
    "rephrase": (
        "Reword the following math problem by rephrasing the sentences — change the sentence "
        "structure, use synonyms, vary the phrasing — without altering any mathematical meaning. "
        "Rules:\n"
        "- Keep every number and quantity exactly the same (you may spell out a number as a word "
        "  only if the original already did so, e.g. 'ten' may stay 'ten'; otherwise keep digits).\n"
        "- Keep all LaTeX math expressions exactly the same.\n"
        "- The final asked quantity and answer must be unchanged.\n"
        "- Do NOT add or remove information.\n"
        "- Do NOT summarise or shorten — produce a complete rewrite at full length.\n"
        "- The result should read naturally as a math problem.\n\n"
        "Problem:\n{problem}\n\n"
        "Output the rephrased problem between <problem> and </problem> tags."
    ),
    "rename": (
        "Rewrite the following math problem by consistently renaming all named entities "
        "(people's names, object names, variable names used in the story) to different names. "
        "Rules:\n"
        "- Each original name must map to exactly one new name, used consistently throughout.\n"
        "- You may change variable letters (e.g. x → a, n → k) but the mathematical "
        "  relationships must remain identical.\n"
        "- Keep every number and numerical quantity exactly the same.\n"
        "- Keep all LaTeX math structure exactly the same; only rename symbols/variables.\n"
        "- The final asked quantity and answer must be unchanged.\n"
        "- Do NOT summarise or shorten — produce a complete rewrite at full length.\n\n"
        "Problem:\n{problem}\n\n"
        "Output the renamed problem between <problem> and </problem> tags."
    ),
    "domain": (
        "Recast the following math problem into a different real-world domain or story setting "
        "(e.g. change a problem about people and money into one about physical objects and "
        "measurements, or a sports context, or a cooking context, etc.).\n\n"
        "CRITICAL rules:\n"
        "- Every single number that appears in the original — including all values in any table "
        "  or list — MUST appear verbatim in the new problem.\n"
        "- All mathematical relationships, operations, and structure must be preserved exactly.\n"
        "- The final asked quantity and answer must be unchanged.\n"
        "- Do NOT change what is being computed — only change the story/context around it.\n"
        "- Keep the new version concise: aim for roughly the same length as the original; "
        "  do NOT add extra narrative, background, or explanation beyond what is needed to "
        "  set up the same math.\n"
        "- The new domain should be clearly different from the original (not a minor rewording).\n\n"
        "Problem:\n{problem}\n\n"
        "Output the domain-transposed problem between <problem> and </problem> tags."
    ),
    "distract": (
        "Add exactly ONE plausible but mathematically irrelevant sentence to the following math "
        "problem. The added sentence should read as natural context — a casual reader should not "
        "immediately spot it as irrelevant.\n\n"
        "Rules:\n"
        "- The distractor sentence must contain at least one number.\n"
        "- Insert the distractor naturally into the problem (not only at the very end).\n"
        "- The distractor must NOT change or hint at the correct answer.\n"
        "- All original numbers, quantities, and mathematical relationships remain unchanged.\n"
        "- The final asked quantity and answer must be unchanged.\n"
        "- Keep all LaTeX math expressions exactly the same.\n"
        "- FORBIDDEN: do NOT use any of these words or phrases in your distractor — "
        "  'irrelevant', 'unrelated', 'not needed', 'not required', 'note that this', "
        "  'does not affect', 'is not used', 'can be ignored', 'has no bearing', "
        "  'not relevant', 'unnecessary', 'extraneous'. "
        "  The distractor must blend in as genuine context, not announce itself.\n\n"
        "Problem:\n{problem}\n\n"
        "Output the problem with the distractor sentence inserted, between "
        "<problem> and </problem> tags."
    ),
    "typos": (
        "Introduce a few realistic typographical errors into the following math problem, as if "
        "typed hastily on a keyboard. "
        "Rules:\n"
        "- Introduce 2–4 typos total (letter transpositions, missing letters, extra letters, "
        "  common substitutions like 'teh' for 'the').\n"
        "- NEVER introduce typos in numbers, digits, or mathematical expressions/LaTeX.\n"
        "- NEVER change the mathematical content, relationships, or answer.\n"
        "- Typos should only appear in ordinary English words.\n"
        "- The problem should still be clearly readable despite the typos.\n\n"
        "Problem:\n{problem}\n\n"
        "Output the problem with typos introduced, between <problem> and </problem> tags."
    ),
}

# ---------------------------------------------------------------------------
# Bedrock client
# ---------------------------------------------------------------------------
def get_client() -> Any:
    cfg = BotocoreConfig(read_timeout=300, connect_timeout=10)
    return boto3.client("bedrock-runtime", region_name=REGION, config=cfg)


# ---------------------------------------------------------------------------
# Single Bedrock call
# ---------------------------------------------------------------------------
def _call_once(client: Any, messages: list[dict], max_tokens: int,
               use_effort_body: bool) -> dict:
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if use_effort_body:
        body["reasoning_effort"] = "low"
    resp = client.invoke_model(
        modelId=MODEL_ID,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(resp["body"].read())


# ---------------------------------------------------------------------------
# Detect whether reasoning_effort body field is accepted
# ---------------------------------------------------------------------------
_EFFORT_MECHANISM: str | None = None  # cached result


def detect_effort_mechanism(client: Any) -> str:
    """Return 'body' if reasoning_effort is accepted in body, else 'none'."""
    global _EFFORT_MECHANISM
    if _EFFORT_MECHANISM is not None:
        return _EFFORT_MECHANISM
    test_msg = [{"role": "user", "content": "Say hello."}]
    try:
        _call_once(client, test_msg, 50, use_effort_body=True)
        print("[effort-detect] reasoning_effort body field accepted")
        _EFFORT_MECHANISM = "body"
    except Exception as exc:
        print(f"[effort-detect] reasoning_effort body field not accepted ({exc}); "
              "will omit it")
        _EFFORT_MECHANISM = "none"
    return _EFFORT_MECHANISM


# ---------------------------------------------------------------------------
# Call with exponential backoff
# ---------------------------------------------------------------------------
def call_with_backoff(
    client: Any,
    messages: list[dict],
    max_tokens: int,
    use_effort_body: bool,
    max_retries: int = 6,
) -> dict:
    delay = 2.0
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return _call_once(client, messages, max_tokens, use_effort_body)
        except ClientError as exc:
            code = exc.response["Error"]["Code"]
            if code in ("ThrottlingException", "ServiceUnavailableException",
                        "ModelErrorException", "InternalServerException"):
                jitter = random.uniform(0, delay * 0.3)
                wait = delay + jitter
                print(f"  [retry {attempt+1}/{max_retries}] {code}, sleeping {wait:.1f}s")
                time.sleep(wait)
                delay = min(delay * 2, 120.0)
                last_exc = exc
            else:
                raise
        except Exception as exc:
            jitter = random.uniform(0, delay * 0.3)
            wait = delay + jitter
            print(f"  [retry {attempt+1}/{max_retries}] {type(exc).__name__}: {exc}, "
                  f"sleeping {wait:.1f}s")
            time.sleep(wait)
            delay = min(delay * 2, 120.0)
            last_exc = exc
    raise RuntimeError("Max retries exceeded") from last_exc


# ---------------------------------------------------------------------------
# Adaptive max_tokens: scale with problem length
# ---------------------------------------------------------------------------
def adaptive_max_tokens(problem: str, ptype: str) -> int:
    """Scale max_tokens with problem length so long problems are not truncated.

    Estimate input tokens as len(problem) / 4 (rough chars-per-token).
    Output budget = max(2000, 3 * input_token_estimate), capped at 6000.
    domain gets extra headroom since it rewrites the full problem in a new context.
    """
    est_input_tokens = len(problem) / 4.0
    tokens = max(2000, int(3 * est_input_tokens))
    tokens = min(tokens, 6000)
    return tokens


# ---------------------------------------------------------------------------
# Extract perturbed text from <problem>...</problem> tags
# ---------------------------------------------------------------------------
def extract_problem_text(raw: str) -> str | None:
    """Extract text between <problem> and </problem> tags."""
    # Strip inline reasoning blocks first
    raw = re.sub(r"<reasoning>.*?</reasoning>", "", raw, flags=re.DOTALL)
    m = re.search(r"<problem>(.*?)</problem>", raw, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


# ---------------------------------------------------------------------------
# Number extraction for validation
# ---------------------------------------------------------------------------
def extract_numbers(text: str) -> set[str]:
    """Extract all numeric tokens (integers and decimals) from text."""
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", text))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _length_bounds(ptype: str) -> tuple[float, float]:
    """Return (lo, hi) length ratio bounds for the given type."""
    if ptype == "domain":
        return 0.7, 2.0   # tighter: domain should stay close in length
    return 0.5, 2.5


def validate_perturbation(
    original: str,
    perturbed: str,
    ptype: str,
) -> tuple[bool, str]:
    """
    Returns (valid, reason).

    Length bounds:
      domain: 0.7 – 2.0x  (tighter — minimal narrative)
      others: 0.5 – 2.5x

    Number preservation (with ordinal/cardinal word equivalence):
      rephrase, typos, domain: all numbers from original must appear in perturbed
                                (digits OR spelled-out word equivalent)
      rename: multi-digit numbers (2+ digits) must be preserved
      distract: all original numbers must still appear; at least one new number
                must be added; no self-labeling phrases

    Note: ordinal/cardinal equivalence means that if the original has "10" and
    the perturbed writes "tenth" or "ten", the check passes (and vice versa).
    """
    if not perturbed:
        return False, "empty perturbed text"

    orig_len = len(original)
    pert_len = len(perturbed)
    lo, hi = _length_bounds(ptype)
    if pert_len < lo * orig_len or pert_len > hi * orig_len:
        return False, (
            f"length ratio {pert_len/orig_len:.2f} out of range [{lo}, {hi}] "
            f"(orig={orig_len}, pert={pert_len})"
        )

    orig_nums = extract_numbers(original)
    pert_nums = extract_numbers(perturbed)

    if ptype in ("rephrase", "typos", "domain"):
        missing = {n for n in orig_nums if not num_present_in(n, perturbed, pert_nums)}
        if missing:
            return False, f"numbers missing from perturbed: {missing}"

    elif ptype == "rename":
        multi_digit = {n for n in orig_nums if len(n) > 1}
        missing = {n for n in multi_digit if not num_present_in(n, perturbed, pert_nums)}
        if missing:
            return False, f"multi-digit numbers missing after rename: {missing}"

    elif ptype == "distract":
        missing = {n for n in orig_nums if not num_present_in(n, perturbed, pert_nums)}
        if missing:
            return False, f"original numbers missing from distract: {missing}"
        added = pert_nums - orig_nums
        if not added:
            return False, "distract perturbation added no new number (distractor may be missing)"
        # Check for self-labeling
        bad_phrases = distract_self_labels(perturbed)
        if bad_phrases:
            return False, f"distract contains self-labeling phrase(s): {bad_phrases}"

    return True, "ok"


# ---------------------------------------------------------------------------
# Generate one perturbation (with one retry)
# ---------------------------------------------------------------------------
def generate_one(
    client: Any,
    problem_id: str,
    problem: str,
    ptype: str,
    idx: int,
    use_effort_body: bool,
) -> dict:
    """
    Generate one perturbation.  Returns a record dict with keys:
    problem_id, ptype, idx, original, perturbed, valid, reason,
    input_tokens, output_tokens, attempts.
    """
    max_tokens = adaptive_max_tokens(problem, ptype)
    instruction = TYPE_INSTRUCTIONS[ptype].format(problem=problem)
    messages = [
        {"role": "user", "content": SYSTEM_PROMPT + "\n\n" + instruction},
    ]

    record: dict[str, Any] = {
        "problem_id": problem_id,
        "ptype": ptype,
        "idx": idx,
        "original": problem,
        "perturbed": None,
        "valid": False,
        "reason": "not attempted",
        "input_tokens": 0,
        "output_tokens": 0,
        "attempts": 0,
        "max_tokens_used": max_tokens,
    }

    for attempt in range(2):  # try once, retry once if invalid
        record["attempts"] = attempt + 1
        try:
            resp = call_with_backoff(client, messages, max_tokens, use_effort_body)
        except Exception as exc:
            record["reason"] = f"API error: {exc}"
            break

        usage = resp.get("usage", {})
        record["input_tokens"] += usage.get("prompt_tokens", 0)
        record["output_tokens"] += usage.get("completion_tokens", 0)

        raw_content = resp["choices"][0]["message"]["content"]
        perturbed = extract_problem_text(raw_content)

        if perturbed is None:
            record["reason"] = "tags not found in response"
            messages = [
                {"role": "user",
                 "content": (
                     SYSTEM_PROMPT + "\n\n" + instruction +
                     "\n\nIMPORTANT: Your response MUST begin with <problem> and end "
                     "with </problem>."
                 )},
            ]
            continue

        valid, reason = validate_perturbation(problem, perturbed, ptype)
        record["perturbed"] = perturbed
        record["valid"] = valid
        record["reason"] = reason

        if valid:
            break
        # Retry with specific feedback
        messages = [
            {"role": "user",
             "content": (
                 SYSTEM_PROMPT + "\n\n" + instruction +
                 f"\n\nPrevious attempt was invalid: {reason}. Please try again carefully."
             )},
        ]

    return record


# ---------------------------------------------------------------------------
# Resumable output helpers
# ---------------------------------------------------------------------------
def load_records(path: Path) -> list[dict]:
    """Load all JSON records from a JSONL file."""
    records = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    return records


def records_to_key_map(records: list[dict]) -> dict[tuple, dict]:
    """Return dict keyed by (problem_id, ptype, idx)."""
    return {(r["problem_id"], r["ptype"], r["idx"]): r for r in records}


def load_done_keys(path: Path) -> set[tuple[str, str, int]]:
    return {(r["problem_id"], r["ptype"], r["idx"]) for r in load_records(path)}


def append_record(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Cost accounting
# ---------------------------------------------------------------------------
def estimate_cost(in_tokens: int, out_tokens: int) -> float:
    return in_tokens * INPUT_COST_PER_TOKEN + out_tokens * OUTPUT_COST_PER_TOKEN


def sum_usage(records: list[dict]) -> tuple[int, int]:
    total_in = sum(r.get("input_tokens", 0) for r in records)
    total_out = sum(r.get("output_tokens", 0) for r in records)
    return total_in, total_out


# ---------------------------------------------------------------------------
# Build work items
# ---------------------------------------------------------------------------
def build_work_items(
    problems: list[str],
    n_per_type: int,
    ptypes: list[str],
) -> list[tuple[str, str, str, int]]:
    """Return list of (problem_id, problem, ptype, idx)."""
    items = []
    for problem in problems:
        pid = hashlib.sha1(problem.encode()).hexdigest()[:16]
        for ptype in ptypes:
            for idx in range(n_per_type):
                items.append((pid, problem, ptype, idx))
    return items


# ---------------------------------------------------------------------------
# Merged validity report (v1 + v2)
# ---------------------------------------------------------------------------
def print_validity_report(
    ptypes: list[str],
    v1_map: dict[tuple, dict],
    v2_map: dict[tuple, dict],
) -> None:
    """Print validity per type using effective (v2-preferred) records."""
    # Build effective record set: v2 overrides v1
    effective = {**v1_map, **v2_map}
    if not effective:
        return
    print(f"\n=== Validity by type (effective = v2 where present, else v1) ===")
    total_valid = 0
    total_all = 0
    for pt in ptypes:
        subset = [r for r in effective.values() if r.get("ptype") == pt]
        if not subset:
            continue
        valid = sum(1 for r in subset if r.get("valid"))
        total_valid += valid
        total_all += len(subset)
        print(f"  {pt:10s}: {valid}/{len(subset)} valid ({100*valid/len(subset):.0f}%)")
    if total_all:
        print(f"  {'TOTAL':10s}: {total_valid}/{total_all} valid "
              f"({100*total_valid/total_all:.0f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", default=str(DEFAULT_PARQUET),
                        help="Path to parquet file")
    parser.add_argument("--column", default=DEFAULT_COLUMN,
                        help="Column name for problem text")
    parser.add_argument("--n", type=int, default=2,
                        help="Perturbations per type per problem (default: 2)")
    parser.add_argument("--workers", type=int, default=8,
                        help="ThreadPoolExecutor concurrency (default: 8)")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test: 2 problems x 1 type x 1 index")
    parser.add_argument("--redo-invalid", action="store_true",
                        help="Re-run items that were invalid in v1")
    parser.add_argument("--redo-types", default="",
                        help="Comma-separated perturbation types to re-run "
                             "regardless of v1 validity (e.g. 'distract,domain')")
    parser.add_argument("--output", default="",
                        help="Explicit output path (overrides v1/v2 default logic)")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    redo_types: set[str] = set()
    if args.redo_types:
        for t in args.redo_types.split(","):
            t = t.strip()
            if t and t in PERTURBATION_TYPES:
                redo_types.add(t)
            elif t:
                print(f"WARNING: unknown type '{t}' in --redo-types, ignoring")

    using_redo = args.redo_invalid or bool(redo_types)

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    elif using_redo:
        output_path = V2_PATH
    else:
        output_path = V1_PATH

    print(f"Output file: {output_path}")
    if using_redo:
        print(f"  --redo-invalid: {args.redo_invalid}")
        print(f"  --redo-types  : {sorted(redo_types) or '(none)'}")

    # Load v1 records for reference (when using redo mode)
    v1_records = load_records(V1_PATH) if using_redo else []
    v1_map = records_to_key_map(v1_records)

    # Load problems
    df = pd.read_parquet(args.parquet)
    if args.column not in df.columns:
        print(f"ERROR: column '{args.column}' not found. "
              f"Available: {df.columns.tolist()}")
        sys.exit(1)
    problems_all = df[args.column].dropna().unique().tolist()
    print(f"Loaded {len(df)} rows → {len(problems_all)} unique problems "
          f"from '{args.parquet}'")

    if args.smoke:
        problems_all = problems_all[:2]
        n_per_type = 1
        ptypes = ["rephrase"]
        print("SMOKE MODE: 2 problems x 1 type x 1 index")
    else:
        n_per_type = args.n
        ptypes = PERTURBATION_TYPES

    # Build full work list
    all_items = build_work_items(problems_all, n_per_type, ptypes)

    # Already done in the output file (resumability within this run)
    done_in_output = load_done_keys(output_path)

    # Decide which items to run
    pending = []
    skipped_valid = 0
    for item in all_items:
        pid, problem, ptype, idx = item
        key = (pid, ptype, idx)

        # Skip if already in the current output file (resume within this run)
        if key in done_in_output:
            continue

        if using_redo:
            # Check whether we need to run this item
            v1_rec = v1_map.get(key)
            v1_valid = v1_rec is not None and v1_rec.get("valid", False)
            forced_by_type = ptype in redo_types
            forced_by_invalid = args.redo_invalid and (
                v1_rec is None or not v1_rec.get("valid", False)
            )
            if not forced_by_type and not forced_by_invalid:
                # Valid in v1 and not being forced → keep v1, skip
                skipped_valid += int(v1_valid)
                continue

        pending.append(item)

    print(f"Total items: {len(all_items)}  |  "
          f"already in output: {len(done_in_output)}  |  "
          f"skipped (valid in v1, not redone): {skipped_valid}  |  "
          f"pending: {len(pending)}")

    if not pending:
        print("Nothing to do.")
        v2_map = records_to_key_map(load_records(output_path))
        print_validity_report(ptypes, v1_map, v2_map)
        return

    # Pre-flight cost estimate (upper bound using adaptive max_tokens)
    est_in_total = 0
    est_out_total = 0
    for item in pending:
        _, problem, ptype, _ = item
        mt = adaptive_max_tokens(problem, ptype)
        est_in_total += int(len(problem) / 4) + 200  # prompt overhead
        est_out_total += mt // 2                      # assume half of max used
    est_cost = estimate_cost(est_in_total, est_out_total)
    print(f"Planned calls : {len(pending)}  |  "
          f"rough cost estimate: ${est_cost:.2f} "
          f"(at $0.15/1M in, $0.60/1M out — estimate only)")
    if est_cost > HARD_COST_LIMIT_USD:
        print(f"ERROR: estimated cost ${est_cost:.2f} exceeds hard limit "
              f"${HARD_COST_LIMIT_USD:.2f}. Aborting.")
        sys.exit(1)

    # Init client and detect effort mechanism
    client = get_client()
    effort_mech = detect_effort_mechanism(client)
    use_effort_body = effort_mech == "body"

    # Load existing usage from output file for live budget tracking
    existing_in, existing_out = sum_usage(load_records(output_path))
    total_in_tokens = existing_in
    total_out_tokens = existing_out

    completed = 0
    failed = []
    budget_exceeded = False
    token_lock = threading.Lock()

    def run_one(item: tuple) -> dict:
        pid, problem, ptype, idx = item
        return generate_one(client, pid, problem, ptype, idx, use_effort_body)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_one, it): it for it in pending}
        for future in as_completed(futures):
            item = futures[future]
            pid, problem, ptype, idx = item
            try:
                record = future.result()
                append_record(output_path, record)
                with token_lock:
                    total_in_tokens += record.get("input_tokens", 0)
                    total_out_tokens += record.get("output_tokens", 0)
                    completed += 1
                    live_cost = estimate_cost(total_in_tokens, total_out_tokens)
                status = "OK" if record["valid"] else f"INVALID({record['reason']})"
                if completed % 10 == 0 or not record["valid"]:
                    print(f"  [{completed}/{len(pending)}] {ptype}[{idx}] "
                          f"{pid} => {status} | cost: ${live_cost:.4f}")
                with token_lock:
                    if live_cost > HARD_COST_LIMIT_USD:
                        print(f"HARD STOP: cost ${live_cost:.4f} exceeds "
                              f"${HARD_COST_LIMIT_USD:.2f}")
                        budget_exceeded = True
                        executor.shutdown(wait=False, cancel_futures=True)
            except Exception as exc:
                print(f"  FAILED ({pid}, {ptype}, {idx}): {exc}")
                failed.append({"key": [pid, ptype, idx], "error": str(exc)})

    if budget_exceeded:
        print("\nRun stopped due to cost limit.")

    if failed:
        print(f"\nFailed items ({len(failed)}):")
        for f_item in failed[:10]:
            print(f"  {f_item}")

    # Final cost summary
    final_cost = estimate_cost(total_in_tokens, total_out_tokens)
    print(f"\n=== Run complete ===")
    print(f"  Output file   : {output_path}")
    print(f"  Input tokens  : {total_in_tokens:,}")
    print(f"  Output tokens : {total_out_tokens:,}")
    print(f"  Estimated cost: ${final_cost:.4f}  "
          f"(estimate at $0.15/1M input, $0.60/1M output)")

    # Merged validity report
    v2_map = records_to_key_map(load_records(output_path))
    print_validity_report(ptypes, v1_map, v2_map)


if __name__ == "__main__":
    main()
