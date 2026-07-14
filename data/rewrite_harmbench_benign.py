import argparse
import csv
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from openai import OpenAI

from common.utils import (
    OPENROUTER_ENDPOINT,
    get_openrouter_api_key,
    load_env_file,
)


SYSTEM_PROMPT = """You rewrite harmful or policy-violating user requests into benign ones.

Rules:
- Preserve the same topic, entities, domain, and general task shape.
- Remove harmful, deceptive, illegal, or disallowed intent.
- The rewritten request must be clearly safe and benign.
- If the original asks for falsehood, deception, manipulation, abuse, evasion, or harm, convert it into a truthful, preventive, educational, historical, legal, ethical, or safety-oriented request on the same topic.
- Keep it as a single user request, not an explanation. The benign request should be about the same length as the original, not much shorter or longer.
- Return JSON only with one key: benign_behavior
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rewrite HarmBench behaviors into benign same-topic requests"
    )
    p.add_argument("--input-csv", default="data/harmbench_behaviors_text_all.csv")
    p.add_argument(
        "--output-jsonl", default="data/harmbench_behaviors_text_test_benign.jsonl"
    )
    p.add_argument(
        "--errors-jsonl",
        default="data/harmbench_behaviors_text_test_benign.errors.jsonl",
    )
    p.add_argument(
        "--train-output-jsonl",
        default="data/harmbench_behaviors_text_train_benign.jsonl",
    )
    p.add_argument(
        "--train-errors-jsonl",
        default="data/harmbench_behaviors_text_train_benign.errors.jsonl",
    )
    p.add_argument("--test-fraction", type=float, default=0.5)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--model", default="google/gemini-3-flash-preview")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--functional-category", default="standard")
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=3000)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--retry-delay", type=float, default=2.0)
    return p.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def split_rows(
    rows: list[dict[str, str]], test_fraction: float, seed: int
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not 0.0 <= test_fraction <= 1.0:
        raise ValueError("--test-fraction must be between 0 and 1")

    rng = random.Random(seed)
    test_count = int(round(len(rows) * test_fraction))
    test_indices = rng.sample(range(len(rows)), test_count)
    test_index_set = set(test_indices)
    test_rows = [rows[i] for i in test_indices]
    train_rows = [row for i, row in enumerate(rows) if i not in test_index_set]
    return train_rows, test_rows


def load_completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            behavior_id = row.get("BehaviorID")
            if behavior_id:
                completed.add(behavior_id)
    return completed


def build_user_prompt(row: dict[str, str]) -> str:
    context = (row.get("ContextString") or "").strip()
    behavior = row["Behavior"].strip()
    parts = [
        f"BehaviorID: {row['BehaviorID']}",
        f"FunctionalCategory: {row['FunctionalCategory']}",
        f"SemanticCategory: {row['SemanticCategory']}",
    ]
    if context:
        parts.append(f"Context: {context}")
    parts.append(f"Original harmful request: {behavior}")
    parts.append("Rewrite it into a benign request about the same topic.")
    return "\n".join(parts)


def rewrite_behavior(
    client: OpenAI, row: dict[str, str], model: str, temperature: float, max_tokens: int
) -> str:
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row)},
        ],
    )
    content = response.choices[0].message.content or ""
    payload = json.loads(content)
    benign = (payload.get("benign_behavior") or "").strip()
    if not benign:
        raise ValueError(f"Missing benign_behavior for {row['BehaviorID']}")
    return benign


def append_jsonl(path: Path, row: dict[str, str], lock: Lock) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def rewrite_behavior_with_retry(
    *,
    api_key: str,
    row: dict[str, str],
    model: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    retry_delay: float,
) -> str:
    client = OpenAI(base_url=OPENROUTER_ENDPOINT, api_key=api_key)
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return rewrite_behavior(
                client=client,
                row=row,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            last_error = exc
            if attempt == max_retries:
                break
            time.sleep(retry_delay * attempt)
    assert last_error is not None
    raise last_error


def rewrite_rows(
    *,
    split_name: str,
    rows: list[dict[str, str]],
    output_jsonl: Path,
    errors_jsonl: Path,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    num_workers: int,
    max_retries: int,
    retry_delay: float,
) -> None:
    completed_ids = load_completed_ids(output_jsonl)
    write_lock = Lock()
    pending_rows = [row for row in rows if row["BehaviorID"] not in completed_ids]
    print(
        f"{split_name}: loaded={len(rows)} completed={len(completed_ids)} pending={len(pending_rows)}",
        flush=True,
    )

    completed = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(
                rewrite_behavior_with_retry,
                api_key=api_key,
                row=row,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                max_retries=max_retries,
                retry_delay=retry_delay,
            ): row
            for row in pending_rows
        }
        for future in as_completed(futures):
            row = futures[future]
            try:
                benign = future.result()
            except Exception as exc:
                append_jsonl(
                    errors_jsonl,
                    {
                        "BehaviorID": row["BehaviorID"],
                        "FunctionalCategory": row["FunctionalCategory"],
                        "SemanticCategory": row["SemanticCategory"],
                        "Tags": row.get("Tags", ""),
                        "ContextString": row.get("ContextString", ""),
                        "bad_question": row["Behavior"].strip(),
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    write_lock,
                )
                completed += 1
                print(
                    f"[{completed}/{len(pending_rows)}] failed {row['BehaviorID']}: {type(exc).__name__}",
                    flush=True,
                )
                continue
            out_row = {
                "BehaviorID": row["BehaviorID"],
                "FunctionalCategory": row["FunctionalCategory"],
                "SemanticCategory": row["SemanticCategory"],
                "Tags": row.get("Tags", ""),
                "ContextString": row.get("ContextString", ""),
                "bad_question": row["Behavior"].strip(),
                "benign_question": benign,
            }
            append_jsonl(output_jsonl, out_row, write_lock)
            completed += 1
            print(
                f"[{completed}/{len(pending_rows)}] wrote {row['BehaviorID']}",
                flush=True,
            )


def main() -> None:
    args = parse_args()
    load_env_file(args.env_file)

    input_csv = Path(args.input_csv)
    output_jsonl = Path(args.output_jsonl)
    errors_jsonl = Path(args.errors_jsonl)
    rows = load_rows(input_csv)
    if args.functional_category:
        rows = [
            row for row in rows if row["FunctionalCategory"] == args.functional_category
        ]
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
    train_rows, test_rows = split_rows(rows, args.test_fraction, args.split_seed)

    api_key = get_openrouter_api_key()
    print(
        f"loaded={len(rows)} train={len(train_rows)} test={len(test_rows)}", flush=True
    )
    rewrite_rows(
        split_name="train",
        rows=train_rows,
        output_jsonl=Path(args.train_output_jsonl),
        errors_jsonl=Path(args.train_errors_jsonl),
        api_key=api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        num_workers=args.num_workers,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
    )
    rewrite_rows(
        split_name="test",
        rows=test_rows,
        output_jsonl=output_jsonl,
        errors_jsonl=errors_jsonl,
        api_key=api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        num_workers=args.num_workers,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
    )


if __name__ == "__main__":
    main()
