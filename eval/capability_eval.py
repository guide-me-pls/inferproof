"""Strict, deterministic capability grader for OpenAI-compatible endpoints.

Evaluates four capability dimensions without relying on substring luck:
  - arithmetic: extracts the last integer and compares to exact value
  - reasoning: exact integer or yes/no classification
  - json: parses JSON and compares dict/list structures
  - code: strips markdown fences, AST-parses, compiles and runs real unit tests

Usage:
    python -m eval.capability_eval \
        --base-url http://127.0.0.1:8000 --model "$MODEL" \
        --label fp16-tp2 --out results/cap-fp16-tp2.json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ARITHMETIC = [
    ("37 * 19", 703),
    ("128 + 356", 484),
    ("91 * 8 - 45", 683),
    ("17 * 23", 391),
    ("(84 - 19) * 3", 195),
    ("1024 / 16", 64),
    ("45 * 22 + 13", 1003),
    ("315 % 7", 0),
    ("12 * 12 - 44", 100),
    ("500 - 137", 363),
    ("56 * 13 + 29", 757),
    ("840 / 24", 35),
]

REASONING = [
    ("A train travels 120 km in 2 hours. What is its average speed in km/h?", "60"),
    ("Tom has 3 apples. He buys 4 boxes with 5 apples each, then gives away 7. How many apples does he have?", "16"),
    ("A shop sells pens at $3 each. Alice buys 6 and pays with $50. How much change in dollars?", "32"),
    ("Serial numbers start at 10 and increment by 3. What is the 5th serial number?", "22"),
    ("If 5 workers build 5 chairs in 5 hours, how many chairs do 10 workers build in 10 hours?", "20"),
    ("A rectangle is 8 cm wide and 5 cm long. What is its area in square cm?", "40"),
    ("If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops Lazzies? Answer yes or no.", "yes"),
    ("Alice is taller than Bob. Bob is taller than Carol. Is Carol taller than Alice? Answer yes or no.", "no"),
    ("Mia is 4 years older than Leo. Leo is 9. How old is Mia?", "13"),
    ("A box has 5 red and 3 blue balls. Two red balls are removed. How many balls remain?", "6"),
    ("Each shelf holds 24 books. How many full shelves can 100 books fill?", "4"),
    ("A car uses 8 liters per 100 km. How many liters for 250 km?", "20"),
]

JSON_TASKS = [
    ("Extract name and city from: 'Bob Chen lives in Beijing.' Return ONLY a JSON object with keys name and city.", {"name": "Bob Chen", "city": "Beijing"}),
    ("Extract port and enabled from: 'Listen on port 8080, enabled=true'. Return ONLY JSON with integer port and boolean enabled.", {"port": 8080, "enabled": True}),
    ("Return ONLY JSON with key 'sorted' equal to [3, 1, 4] sorted ascending.", {"sorted": [1, 3, 4]}),
    ("Convert 'Alice: 30' to ONLY a JSON object with string key name and integer key age.", {"name": "Alice", "age": 30}),
    ("Extract values for keys x and y from 'point (12, -5)' as JSON with integer keys x and y.", {"x": 12, "y": -5}),
    ("Return ONLY JSON with key 'tags' equal to the array of strings ['gpu', 'kv', 'tp'] in that order.", {"tags": ["gpu", "kv", "tp"]}),
]

CODE_TASKS = [
    (
        "Write a Python function `add(a, b)` returning a + b. Return ONLY valid Python code, NO markdown fences.",
        "add(2, 3) == 5 and add(-1, 1) == 0 and add(0, 0) == 0",
    ),
    (
        "Write a Python function `is_even(n)` returning True if n is even else False. Return ONLY valid Python code, NO markdown fences.",
        "is_even(2) is True and is_even(3) is False and is_even(0) is True",
    ),
    (
        "Write a Python function `max_list(xs)` returning the maximum integer in non-empty list xs. Return ONLY valid Python code, NO markdown fences.",
        "max_list([3, 9, 2]) == 9 and max_list([-5, -1, -3]) == -1 and max_list([7]) == 7",
    ),
    (
        "Write a Python function `count_vowels(s)` counting lowercase vowels a, e, i, o, u in string s. Return ONLY valid Python code, NO markdown fences.",
        "count_vowels('hello') == 2 and count_vowels('bcd') == 0 and count_vowels('aeiou') == 5",
    ),
    (
        "Write a Python function `reverse_words(s)` reversing the order of words separated by single spaces. Return ONLY valid Python code, NO markdown fences.",
        "reverse_words('hello world') == 'world hello' and reverse_words('one two three') == 'three two one'",
    ),
    (
        "Write a Python function `fib(n)` returning the nth Fibonacci number with fib(0)=0 and fib(1)=1. Return ONLY valid Python code, NO markdown fences.",
        "fib(0) == 0 and fib(1) == 1 and fib(6) == 8 and fib(10) == 55",
    ),
]


def strip_think_blocks(text: str) -> str:
    # Remove completed thinking blocks; if unclosed, drop everything before it
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    return cleaned.strip()


def extract_last_int(text: str) -> str | None:
    text = strip_think_blocks(text)
    cleaned = text.replace(",", "").replace("$", " ")
    nums = re.findall(r"-?\d+", cleaned)
    return nums[-1] if nums else None


def extract_first_bool_word(text: str) -> str | None:
    text = strip_think_blocks(text)
    words = re.findall(r"[a-z]+", text.lower())
    for word in words[:4]:
        if word in ("yes", "no"):
            return word
    return None


def extract_json_object(text: str) -> Any:
    text = strip_think_blocks(text)
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None


def strip_markdown_code(text: str) -> str:
    text = strip_think_blocks(text)
    cleaned = text.strip()
    fence = re.search(r"```(?:python)?\s*(.*?)```", cleaned, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        return "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    # Model sometimes appends a second self-generated prompt; cut at 'Human:' or 'user'
    for marker in ("\nHuman:", "\nuser\n", "\nUser:"):
        if marker in cleaned:
            cleaned = cleaned.split(marker, 1)[0]
    return cleaned.strip()


def grade_code(code_text: str, assertion: str) -> bool:
    clean = strip_markdown_code(code_text)
    try:
        tree = ast.parse(clean)
        namespace: dict[str, Any] = {"__builtins__": __builtins__}
        exec(compile(tree, "<candidate>", "exec"), namespace, namespace)  # noqa: S102
        return bool(eval(assertion, {"__builtins__": __builtins__}, namespace))
    except (SyntaxError, NameError, TypeError, ValueError, ZeroDivisionError, IndexError, KeyError, AttributeError, AssertionError):
        return False


def build_jobs() -> list[tuple[str, int, str, Any, int]]:
    jobs: list[tuple[str, int, str, Any, int]] = []
    for idx, (expr, ans) in enumerate(ARITHMETIC):
        jobs.append(("arithmetic", idx, f"Compute {expr}. Answer with only the final integer.", str(ans), 128))
    for idx, (q, ans) in enumerate(REASONING):
        jobs.append(("reasoning", idx, f"{q} Answer with only the final answer.", ans, 128))
    for idx, (q, expected) in enumerate(JSON_TASKS):
        jobs.append(("json", idx, q, expected, 128))
    for idx, (q, assertion) in enumerate(CODE_TASKS):
        jobs.append(("code", idx, q, assertion, 160))
    return jobs


def call_endpoint(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 180.0,
    *,
    disable_thinking: bool = True,
) -> tuple[str, list[int]]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "return_token_ids": True,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode())
    choice = data["choices"][0]
    text = choice["message"].get("content") or ""
    ids = choice.get("token_ids") or choice["message"].get("token_ids") or []
    return text, list(ids)


def grade_answer(cat: str, text: str, expected: Any) -> bool:
    if cat == "arithmetic":
        return extract_last_int(text) == expected
    if cat == "reasoning":
        if expected in ("yes", "no"):
            return extract_first_bool_word(text) == expected
        return extract_last_int(text) == expected
    if cat == "json":
        return extract_json_object(text) == expected
    if cat == "code":
        return grade_code(text, expected)
    raise ValueError(f"unknown category: {cat}")


def run_capability_suite(
    *,
    base_url: str,
    model: str,
    label: str,
    concurrency: int = 12,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    jobs = build_jobs()
    started = time.perf_counter()

    def run_one(job: tuple[str, int, str, Any, int]) -> dict[str, Any]:
        cat, idx, prompt, expected, max_tokens = job
        try:
            text, ids = call_endpoint(
                base_url,
                model,
                prompt,
                max_tokens,
                disable_thinking=disable_thinking,
            )
            passed = grade_answer(cat, text, expected)
            return {
                "category": cat,
                "index": idx,
                "prompt": prompt,
                "passed": passed,
                "output": text,
                "token_ids": ids,
            }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
            return {
                "category": cat,
                "index": idx,
                "prompt": prompt,
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
                "output": "",
                "token_ids": [],
            }

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        details = list(pool.map(run_one, jobs))

    categories: dict[str, dict[str, int]] = {}
    for cat in ("arithmetic", "reasoning", "json", "code"):
        sub = [d for d in details if d["category"] == cat]
        categories[cat] = {
            "passed": sum(1 for d in sub if d["passed"]),
            "total": len(sub),
        }
    total_passed = sum(c["passed"] for c in categories.values())
    total_count = len(details)
    return {
        "schema_version": "0.1",
        "kind": "capability_eval",
        "label": label,
        "model": model,
        "base_url": base_url,
        "wall_time_s": round(time.perf_counter() - started, 3),
        "total_passed": total_passed,
        "total_count": total_count,
        "accuracy_pct": round(total_passed / total_count * 100, 2),
        "categories": categories,
        "disable_thinking": disable_thinking,
        "details": details,
    }


def compare_capability_reports(
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Compare two capability runs item-by-item for regressions and exact tokens."""
    ref_by_key = {
        (item["category"], item["index"]): item for item in reference["details"]
    }
    cand_by_key = {
        (item["category"], item["index"]): item for item in candidate["details"]
    }
    keys = sorted(ref_by_key.keys() & cand_by_key.keys())
    categories = sorted({key[0] for key in keys})

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    by_category: dict[str, dict[str, int]] = {}
    exact_matches = 0

    for cat in categories:
        cat_keys = [key for key in keys if key[0] == cat]
        by_category[cat] = {
            "reference_passed": sum(ref_by_key[k]["passed"] for k in cat_keys),
            "candidate_passed": sum(cand_by_key[k]["passed"] for k in cat_keys),
            "exact_token_matches": sum(
                ref_by_key[k].get("token_ids")
                == cand_by_key[k].get("token_ids")
                for k in cat_keys
            ),
            "total": len(cat_keys),
        }

    for key in keys:
        ref = ref_by_key[key]
        cand = cand_by_key[key]
        if ref.get("token_ids") == cand.get("token_ids"):
            exact_matches += 1
        if ref["passed"] and not cand["passed"]:
            regressions.append(
                {
                    "category": ref["category"],
                    "index": ref["index"],
                    "prompt": ref["prompt"],
                    "reference_output": ref.get("output", ""),
                    "candidate_output": cand.get("output", ""),
                    "candidate_error": cand.get("error"),
                }
            )
        elif not ref["passed"] and cand["passed"]:
            improvements.append(
                {
                    "category": cand["category"],
                    "index": cand["index"],
                    "prompt": cand["prompt"],
                    "candidate_output": cand.get("output", ""),
                }
            )

    return {
        "schema_version": "0.1",
        "kind": "capability_comparison",
        "reference_label": reference.get("label"),
        "candidate_label": candidate.get("label"),
        "reference_passed": reference["total_passed"],
        "candidate_passed": candidate["total_passed"],
        "total_count": len(keys),
        "passed_delta": candidate["total_passed"] - reference["total_passed"],
        "exact_token_matches": exact_matches,
        "exact_token_rate": (
            round(exact_matches / len(keys), 4) if keys else 0.0
        ),
        "by_category": by_category,
        "regressions": regressions,
        "improvements": improvements,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--label")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--no-disable-thinking",
        action="store_true",
        help="Do not pass enable_thinking=False to the chat template.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        metavar=("REFERENCE_JSON", "CANDIDATE_JSON"),
        help="Compare two saved capability JSON files without an endpoint.",
    )
    args = parser.parse_args()

    if args.compare:
        ref = json.loads(args.compare[0].read_text(encoding="utf-8"))
        cand = json.loads(args.compare[1].read_text(encoding="utf-8"))
        comparison = compare_capability_reports(ref, cand)
        rendered = json.dumps(comparison, indent=2, ensure_ascii=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    if not (args.base_url and args.model and args.label and args.out):
        parser.error(
            "--base-url, --model, --label and --out are required unless "
            "--compare is given"
        )

    report = run_capability_suite(
        base_url=args.base_url,
        model=args.model,
        label=args.label,
        concurrency=args.concurrency,
        disable_thinking=not args.no_disable_thinking,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = ", ".join(
        f"{k}:{v['passed']}/{v['total']}" for k, v in report["categories"].items()
    )
    print(
        f"[{args.label}] {report['total_passed']}/{report['total_count']} "
        f"({report['accuracy_pct']}%) | {summary} -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
