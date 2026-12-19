"""Score vLLM generations against reference answers.

    python labels/score_generations.py --gen artifacts/gen/official36 \
        --answers data/train_main_answers.parquet --out artifacts/gen/official36_scored.parquet

``--gen`` is a directory containing <model-slug>/.../generations.jsonl files
(as copied back from the GPU job). ``--answers`` needs problem_id and answer. Output: one row
per (model, problem, variant) with accuracy, answer/finish rates and token use.
Rows without a reference answer get accuracy NaN but keep the other stats, plus
the majority answer and its frequency (self-consistency).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd


def normalize(answer: str | None) -> str | None:
    if answer is None:
        return None
    a = answer.strip().strip("$").strip()
    a = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\\[,;:! ]|\\left|\\right|\s+", "", a)
    a = a.replace("\\dfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    a = a.rstrip(".")
    a = re.sub(r"^[A-Za-z]\w*=", "", a)  # "x=3" -> "3"
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", a)
    if m:
        a = f"{m.group(1)}/{m.group(2)}"
    try:
        value = Fraction(a.replace(",", "")) if re.fullmatch(r"-?[\d,]+(\.\d+)?(/\d+)?", a) else None
    except (ValueError, ZeroDivisionError):
        value = None
    if value is not None:
        return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    return a


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", type=Path, required=True)
    parser.add_argument("--answers", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    reference = {}
    if args.answers and args.answers.exists():
        ans = pd.read_parquet(args.answers)
        reference = {p: normalize(str(a)) for p, a in zip(ans.problem_id, ans.answer) if pd.notna(a)}

    rows = []
    for path in sorted(args.gen.rglob("generations.jsonl")):
        for line in path.open(encoding="utf-8"):
            rec = json.loads(line)
            answers = [normalize(s["answer"]) for s in rec["samples"]]
            found = [a for a in answers if a is not None]
            majority, majority_n = Counter(found).most_common(1)[0] if found else (None, 0)
            ref = reference.get(rec["problem_id"])
            rows.append({
                "model_id": rec["model_id"],
                "problem_id": rec["problem_id"],
                "variant": rec["variant"],
                "n": len(answers),
                "accuracy": float(np.mean([a == ref for a in answers])) if ref is not None else np.nan,
                "answer_rate": len(found) / len(answers),
                "finished_rate": float(np.mean([s["finish_reason"] == "stop" for s in rec["samples"]])),
                "mean_tokens": float(np.mean([s["n_tokens"] for s in rec["samples"]])),
                "max_tokens": int(max(s["n_tokens"] for s in rec["samples"])),
                "majority_answer": majority,
                "majority_frac": majority_n / len(answers),
                "reference": ref,
            })
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    print(out.groupby("model_id")[["accuracy", "answer_rate", "finished_rate", "mean_tokens", "majority_frac"]]
          .mean().round(3).to_string())
    print(f"{len(out)} rows -> {args.out}")


if __name__ == "__main__":
    main()
