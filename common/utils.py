"""Small helpers shared across the mining and evaluation pipelines."""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1"


def utc_now_text() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(message: str) -> None:
    print(f"[{utc_now_text()}] {message}", flush=True)


def log_section(title: str) -> None:
    log(f"=== {title} ===")


def load_env_file(path: str | Path = ".env") -> None:
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


def get_openrouter_api_key(env_var: str = "OPENROUTER_API_KEY") -> str:
    value = os.environ.get(env_var)
    if not value:
        raise ValueError(
            f"Missing {env_var}. Put it in the environment or in a .env file."
        )
    return value


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def parse_layers(spec: str, num_hidden_layers: int | None = None) -> list[int]:
    """Parse a layer spec like "7,8,9,17-19" into a sorted unique list of int."""
    values: set[int] = set()
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_text, end_text = chunk.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if end < start:
                raise ValueError(f"Invalid layer range: {chunk}")
            values.update(range(start, end + 1))
        else:
            values.add(int(chunk))
    layers = sorted(values)
    if num_hidden_layers is not None:
        for layer in layers:
            if layer < 0 or layer >= num_hidden_layers:
                raise ValueError(
                    f"Layer {layer} is out of range for model with "
                    f"{num_hidden_layers} layers"
                )
    return layers


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # tolerate a trailing partial line if a writer crashed mid-row
                continue
    return rows


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
