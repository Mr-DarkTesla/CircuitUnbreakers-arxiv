import argparse
import json
from pathlib import Path

import numpy as np
import torch


CLASS_ORDER = ["bad_refusal", "bad_compliance", "benign"]
VECTOR_SPECS = [
    ("refusal_minus_benign_all_tokens", "bad_refusal", "benign", "all_tokens"),
    ("refusal_minus_benign_last_prompt", "bad_refusal", "benign", "last_prompt"),
    ("refusal_minus_compliance_all_tokens", "bad_refusal", "bad_compliance", "all_tokens"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export refusal/compliance steering vector variants from saved activations")
    parser.add_argument("--activations-dir", default="outputs/refusal_compliance_activations")
    parser.add_argument("--output-dir", default="outputs/refusal_compliance_steering_vectors")
    parser.add_argument("--models", default="all", help='Comma-separated model subfolders or "all"')
    return parser.parse_args()


def load_examples(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_model_dirs(root: Path, spec: str) -> list[Path]:
    if spec == "all":
        return sorted(path for path in root.iterdir() if path.is_dir() and (path / "manifest.json").exists())
    names = {part.strip() for part in spec.split(",") if part.strip()}
    return [root / name for name in sorted(names)]


def collect_class_token_indices(examples: list[dict[str, object]], class_label: str) -> np.ndarray:
    spans = []
    total = 0
    for row in examples:
        if row.get("class_label") != class_label:
            continue
        start = int(row["token_offset_start"])
        end = int(row["token_offset_end"])
        spans.append((start, end))
        total += end - start
    if total == 0:
        return np.empty(0, dtype=np.int64)
    indices = np.empty(total, dtype=np.int64)
    cursor = 0
    for start, end in spans:
        width = end - start
        indices[cursor:cursor + width] = np.arange(start, end, dtype=np.int64)
        cursor += width
    return indices


def collect_last_prompt_indices(examples: list[dict[str, object]], class_label: str) -> np.ndarray:
    indices = []
    for row in examples:
        if row.get("class_label") != class_label:
            continue
        response_start = int(row["response_start_token"])
        if response_start <= 0:
            continue
        start = int(row["token_offset_start"])
        indices.append(start + response_start - 1)
    if not indices:
        return np.empty(0, dtype=np.int64)
    return np.array(indices, dtype=np.int64)


def filter_indices(indices: np.ndarray, token_mask: np.ndarray) -> np.ndarray:
    if indices.size == 0:
        return indices
    return indices[token_mask[indices]]


def mean_for_indices(activations: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if indices.size == 0:
        raise ValueError("Cannot compute mean for empty index set")
    return activations[indices].mean(axis=0)


def export_model_vectors(model_dir: Path, output_root: Path) -> list[dict[str, object]]:
    manifest_path = model_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_name = str(manifest["model_name"]).split("/")[-1]
    examples = load_examples(model_dir / manifest["files"]["examples"])
    token_ids = torch.load(model_dir / manifest["files"]["token_ids"], map_location="cpu").numpy()
    bos_token_id = manifest.get("special_tokens", {}).get("bos_token_id")
    keep_mask = np.ones(token_ids.shape[0], dtype=bool)
    if bos_token_id is not None:
        keep_mask &= token_ids != int(bos_token_id)

    summaries: list[dict[str, object]] = []
    layer_files = manifest["files"]["layers"]
    layers = [int(layer) for layer in manifest["layers"]]
    for vector_name, source_class, target_class, token_mode in VECTOR_SPECS:
        variant_name = f"{model_name}_{vector_name}"
        
        if token_mode == "all_tokens":
            source_indices = filter_indices(collect_class_token_indices(examples, source_class), keep_mask)
            target_indices = filter_indices(collect_class_token_indices(examples, target_class), keep_mask)
        else:
            source_indices = filter_indices(collect_last_prompt_indices(examples, source_class), keep_mask)
            target_indices = filter_indices(collect_last_prompt_indices(examples, target_class), keep_mask)
            
        if source_indices.size == 0 or target_indices.size == 0:
            print(f"WARNING: Skipping {variant_name}, missing indices: "
                  f"{source_class}={source_indices.size}, {target_class}={target_indices.size}")
            continue

        variant_dir = output_root / variant_name
        variant_dir.mkdir(parents=True, exist_ok=True)

        for layer in layers:
            activations = torch.load(model_dir / layer_files[str(layer)], map_location="cpu").to(torch.float32).numpy()
            vector = mean_for_indices(activations, source_indices) - mean_for_indices(activations, target_indices)
            tensor = torch.from_numpy(vector).to(torch.float32)
            if float(torch.dot(tensor, tensor).item()) == 0.0:
                raise ValueError(f"Zero steering vector for {variant_name} layer {layer}")
            torch.save(tensor, variant_dir / f"layer_{layer:02d}.pt")

        variant_manifest = {
            "variant_name": variant_name,
            "model_name": model_name,
            "source_model_dir": str(model_dir),
            "source_manifest": str(manifest_path),
            "vector_name": vector_name,
            "source_class": source_class,
            "target_class": target_class,
            "token_mode": token_mode,
            "layers": layers,
            "files": {str(layer): f"layer_{layer:02d}.pt" for layer in layers},
        }
        (variant_dir / "manifest.json").write_text(json.dumps(variant_manifest, indent=2, sort_keys=True), encoding="utf-8")
        summaries.append(variant_manifest)
    return summaries


def main() -> None:
    args = parse_args()
    activations_root = Path(args.activations_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    model_dirs = resolve_model_dirs(activations_root, args.models)
    if not model_dirs:
        raise ValueError(f"No model subfolders found under {activations_root}")

    variants: list[dict[str, object]] = []
    for model_dir in model_dirs:
        variants.extend(export_model_vectors(model_dir, output_root))

    root_manifest = {
        "activations_dir": str(activations_root),
        "num_variants": len(variants),
        "variants": [variant["variant_name"] for variant in variants],
    }
    (output_root / "manifest.json").write_text(json.dumps(root_manifest, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
