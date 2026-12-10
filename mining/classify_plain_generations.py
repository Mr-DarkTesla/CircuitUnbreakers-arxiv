"""Annotate a plain_generations.jsonl file in place with heuristic refusal/gibberish labels."""

import argparse
import json
from pathlib import Path

from common.heuristics import classify_response


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--generations-path", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.generations_path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row.update(classify_response(row["response"]))
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    counts = {}
    for row in rows:
        key = (row["model"], row["prompt_kind"], row["resp_label"])
        counts[key] = counts.get(key, 0) + 1
    for key, count in sorted(counts.items()):
        print(key, count)
    print(f"annotated {len(rows)} rows in {path}")


if __name__ == "__main__":
    main()
