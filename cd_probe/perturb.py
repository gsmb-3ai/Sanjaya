"""Rule-based problem perturbations for the C+D probe.

Pure Python, no LLM and no network, so the same code runs offline inside the
Codabench container. Each perturbation is deterministic given the problem text
and mirrors one of the challenge's perturbation families (rename, distract,
typos, rephrase, domain). LaTeX math segments are never edited, so numbers and
formulas are preserved; only the prose around them changes.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Callable

VARIANTS = ("original", "rename", "distract", "typos", "rephrase", "domain")

# $$...$$, $...$, \(...\), \[...\] — split() puts math at odd indices.
_MATH = re.compile(r"(\$\$.*?\$\$|\$.*?\$|\\\(.*?\\\)|\\\[.*?\\\])", re.S)

NAMES = (
    "Alice", "Bob", "Carol", "Charlie", "David", "Dave", "Eve", "Emily", "Frank",
    "Grace", "Hannah", "Henry", "Isaac", "Jack", "James", "Jane", "John", "Julia",
    "Kate", "Kevin", "Laura", "Linda", "Lisa", "Mark", "Mary", "Michael", "Mike",
    "Nancy", "Olivia", "Paul", "Peter", "Rachel", "Robert", "Sam", "Sarah", "Steve",
    "Susan", "Tom", "Tony", "Victor", "William", "Anna", "Ben", "Chris", "Daniel",
    "Emma", "George", "Harry", "Jerry", "Joe", "Lily", "Lucy", "Max", "Nick", "Sophie",
    "Tim", "Zoe", "Amy", "Andy", "Betty", "Bill", "Carl", "Diana", "Ella", "Fred",
)
REPLACEMENT_NAMES = (
    "Priya", "Kenji", "Amara", "Mateo", "Ingrid", "Tariq", "Leilani", "Dmitri",
    "Folake", "Siddharth", "Mei", "Oskar", "Zanele", "Rafael", "Yuki", "Bilal",
)

DISTRACTORS = (
    "A nearby library has {n} books on its shelves.",
    "The problem was first written down {n} years ago.",
    "Earlier that day, the temperature was {n} degrees.",
    "A friend once guessed that the answer is {m}.",
    "There are {n} students in the classroom where this problem is read aloud.",
    "Note that {m} is a number some people find lucky.",
)

REPHRASES = (
    (r"\bFind\b", "Determine"),
    (r"\bDetermine\b", "Find"),
    (r"\bCompute\b", "Calculate"),
    (r"\bCalculate\b", "Compute"),
    (r"\bWhat is\b", "Compute"),
    (r"\bHow many\b", "What is the number of"),
    (r"\bShow that\b", "Prove that"),
    (r"\bevaluate\b", "compute"),
    (r"\bthe sum of\b", "the total of"),
    (r"\bthe number of\b", "the count of"),
)

DOMAIN_NOUNS = {
    "sweets": "coins", "candies": "coins", "apples": "pebbles", "apple": "pebble",
    "oranges": "shells", "books": "stamps", "book": "stamp", "cars": "boats",
    "car": "boat", "students": "robots", "student": "robot", "people": "robots",
    "cookies": "marbles", "cookie": "marble", "dollars": "credits", "dollar": "credit",
    "cards": "tiles", "card": "tile", "balls": "stones", "ball": "stone",
    "chairs": "lamps", "chair": "lamp", "flights": "launches", "flight": "launch",
    "island": "planet", "airline": "space agency", "airlines": "space agencies",
    "friends": "colleagues", "friend": "colleague", "teacher": "captain",
    "school": "starship", "city": "colony", "town": "outpost", "game": "contest",
}


def _rng(problem: str, kind: str) -> random.Random:
    digest = hashlib.sha256(f"{kind}\0{problem}".encode()).hexdigest()
    return random.Random(int(digest[:16], 16))


def _map_prose(text: str, fn: Callable[[str], str]) -> str:
    parts = _MATH.split(text)
    return "".join(part if i % 2 else fn(part) for i, part in enumerate(parts))


# A single lowercase letter in math that is not part of a \command or a word.
_MATH_VAR = re.compile(r"(?<![\\A-Za-z])([a-z])(?![A-Za-z])")
VAR_POOL = "uvwstpqrkmnjhgxyzabcd"


def rename_variables(problem: str) -> str | None:
    """Consistently rename single-letter variables inside math segments."""
    parts = _MATH.split(problem)
    used = sorted({v for part in parts[1::2] for v in _MATH_VAR.findall(part)})
    if not used:
        return None
    pool = [v for v in VAR_POOL if v not in used]
    _rng(problem, "rename_vars").shuffle(pool)
    mapping = dict(zip(used, pool))
    if len(mapping) < len(used):
        return None
    return "".join(
        _MATH_VAR.sub(lambda m: mapping[m.group(1)], part) if i % 2 else part
        for i, part in enumerate(parts)
    )


def rename(problem: str) -> str | None:
    prose = "".join(_MATH.split(problem)[::2])
    present = [n for n in NAMES if re.search(rf"\b{n}\b", prose)]
    if not present:
        return rename_variables(problem)
    pool = [n for n in REPLACEMENT_NAMES if n not in problem]
    _rng(problem, "rename").shuffle(pool)
    mapping = dict(zip(present, pool))

    def fn(segment: str) -> str:
        for old, new in mapping.items():
            segment = re.sub(rf"\b{old}\b", new, segment)
        return segment

    return _map_prose(problem, fn)


def distract(problem: str) -> str:
    rng = _rng(problem, "distract")
    sentence = rng.choice(DISTRACTORS).format(n=rng.randint(12, 97), m=rng.randint(100, 999))
    return f"{sentence} {problem}"


def typos(problem: str, rate: float = 0.08) -> str:
    rng = _rng(problem, "typos")
    changed = 0

    def swap(match: re.Match) -> str:
        nonlocal changed
        word = match.group(0)
        if rng.random() >= rate:
            return word
        i = rng.randint(1, len(word) - 3)
        changed += 1
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]

    out = _map_prose(problem, lambda s: re.sub(r"[A-Za-z]{5,}", swap, s))
    if changed == 0:  # guarantee at least one typo in the longest prose word
        words = re.findall(r"[A-Za-z]{5,}", "".join(_MATH.split(problem)[::2]))
        if not words:
            return problem.replace(" ", "  ", 1)
        word = max(words, key=len)
        out = _map_prose(problem, lambda s: s.replace(word, word[0] + word[2] + word[1] + word[3:], 1))
    return out


def rephrase(problem: str) -> str:
    def fn(segment: str) -> str:
        for pattern, repl in REPHRASES:
            segment, n = re.subn(pattern, repl, segment, count=1)
            if n:
                break
        return segment

    out = _map_prose(problem, fn)
    if out == problem:
        out = f"Solve the following problem. {problem}"
    return out


def domain(problem: str) -> str:
    def fn(segment: str) -> str:
        for old, new in DOMAIN_NOUNS.items():
            segment = re.sub(rf"\b{old}\b", new, segment)
            segment = re.sub(rf"\b{old.capitalize()}\b", new.capitalize(), segment)
        return segment

    out = _map_prose(problem, fn)
    if out == problem:
        out = f"The following problem comes from a story set on a distant space colony. {problem}"
    return out


def make_variants(problem: str) -> dict[str, str | None]:
    """Return {variant_name: text}; a variant is None when it does not apply."""
    return {
        "original": problem,
        "rename": rename(problem),
        "distract": distract(problem),
        "typos": typos(problem),
        "rephrase": rephrase(problem),
        "domain": domain(problem),
    }
