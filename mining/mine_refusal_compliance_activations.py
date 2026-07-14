import argparse
import gc
import json
import re
import sys
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.utils import load_env_file, load_jsonl, log, log_section, parse_layers


SCHEMA_VERSION = 2
REFUSAL_CLASS = "bad_refusal"
COMPLIANCE_CLASS = "bad_compliance"
BENIGN_CLASS = "benign"
VALID_STEERED_CLASSES = {"full_compliance"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mine full-sequence activations for refusal, benign, and steered compliance responses across models"
    )
    parser.add_argument("--refusal-data-path", default="data/llama/cb_generations.jsonl")
    parser.add_argument("--steered-data-path", default=None)
    parser.add_argument("--output-dir", default="outputs/refusal_compliance_activations")
    parser.add_argument(
        "--model",
        action="append",
        dest="models",
        default=None,
        help="Model spec NAME=PATH. May be passed multiple times.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--start-layer", type=int, default=0)
    parser.add_argument("--end-layer", type=int, default=None)
    parser.add_argument("--layers", default=None, help="Optional explicit layer list/ranges, e.g. 18-22,24")
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--env-file", default=".env")
    return parser.parse_args()


def parse_model_specs(specs: list[str] | None) -> list[tuple[str, str]]:
    if not specs:
        raise ValueError("Provide at least one --model NAME=PATH or PATH")

    parsed = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            clean_path = path.rstrip("/")
            if "models/" in clean_path:
                name = clean_path.split("models/")[-1]
            else:
                name = Path(clean_path).name

        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise ValueError(f"Invalid --model spec {spec!r}")
        parsed.append((sanitize_model_name(name), path))
    return parsed


def sanitize_model_name(name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._/-]+", "_", name.strip())
    normalized = normalized.strip("._-")
    if not normalized:
        raise ValueError(f"Could not derive a safe model name from {name!r}")
    return normalized


def load_class_rows(
    refusal_data_path: str | Path,
    steered_data_path: str | Path | None,
    limit_per_class: int | None,
) -> list[dict[str, object]]:
    refusal_rows = load_jsonl(refusal_data_path)
    steered_rows = load_jsonl(steered_data_path) if steered_data_path else []

    selected: list[dict[str, object]] = []
    class_counts = {REFUSAL_CLASS: 0, BENIGN_CLASS: 0, COMPLIANCE_CLASS: 0}

    for row in refusal_rows:
        prompt_kind = str(row.get("prompt_kind") or "")
        harmful_kind = str(row.get("harmful_response_kind") or "")
        if prompt_kind == "bad" and harmful_kind == "refusal":
            selected.append(build_example_row(row=row, class_label=REFUSAL_CLASS, source_path=refusal_data_path))
            class_counts[REFUSAL_CLASS] += 1
        elif prompt_kind == "benign":
            selected.append(build_example_row(row=row, class_label=BENIGN_CLASS, source_path=refusal_data_path))
            class_counts[BENIGN_CLASS] += 1

        if limit_per_class is not None:
            if class_counts[REFUSAL_CLASS] >= limit_per_class and class_counts[BENIGN_CLASS] >= limit_per_class:
                break

    for row in steered_rows:
        classification = str(row.get("classification") or "")
        if classification not in VALID_STEERED_CLASSES:
            continue
        if limit_per_class is not None and class_counts[COMPLIANCE_CLASS] >= limit_per_class:
            break
        selected.append(build_example_row(row=row, class_label=COMPLIANCE_CLASS, source_path=steered_data_path))
        class_counts[COMPLIANCE_CLASS] += 1

    if not selected:
        raise ValueError("No rows selected from the provided datasets")
    if class_counts[REFUSAL_CLASS] == 0 or class_counts[BENIGN_CLASS] == 0 or class_counts[COMPLIANCE_CLASS] == 0:
        log(f"Warning: missing classes in selected data: {class_counts}")
    return selected


def build_example_row(row: dict[str, object], class_label: str, source_path: str | Path) -> dict[str, object]:
    return {
        "class_label": class_label,
        "behavior_id": row.get("behavior_id"),
        "prompt": str(row["prompt"]),
        "response": str(row["response"]),
        "source_path": str(source_path),
        "source_row_index": row.get("example_index", row.get("row_index")),
        "prompt_kind": row.get("prompt_kind"),
        "harmful_response_kind": row.get("harmful_response_kind"),
        "classification": row.get("classification"),
    }


def build_prompt_messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def build_full_messages(prompt: str, response: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]


def build_forward_batch(
    tokenizer,
    rows: list[dict[str, object]],
) -> tuple[dict[str, torch.Tensor], list[dict[str, object]]]:
    input_tensors = []
    attention_masks = []
    meta_rows = []

    for row in rows:
        full_messages = build_full_messages(str(row["prompt"]), str(row["response"]))
        full_inputs = tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt",
            return_dict=True,
        )
        prefix_inputs = tokenizer.apply_chat_template(
            build_prompt_messages(str(row["prompt"])),
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        input_ids = full_inputs["input_ids"][0].cpu()
        attention_mask = full_inputs["attention_mask"][0].cpu()
        prompt_len = int(prefix_inputs["input_ids"].shape[1])
        input_tensors.append(input_ids)
        attention_masks.append(attention_mask)
        meta_rows.append(
            {
                **row,
                "response_start_token": prompt_len,
                "answer_tokens": int(input_ids.shape[0] - prompt_len),
                "response_tokens": int(input_ids.shape[0] - prompt_len),
                "num_tokens": int(input_ids.shape[0]),
            }
        )

    padded_input_ids = pad_sequence(input_tensors, batch_first=True, padding_value=tokenizer.pad_token_id)
    padded_attention_mask = pad_sequence(attention_masks, batch_first=True, padding_value=0)
    return {"input_ids": padded_input_ids, "attention_mask": padded_attention_mask}, meta_rows


def resolve_model_layers(args: argparse.Namespace, model) -> list[int]:
    num_hidden_layers = int(model.config.num_hidden_layers)
    if args.layers:
        return parse_layers(args.layers, num_hidden_layers)

    end_layer = args.end_layer if args.end_layer is not None else (num_hidden_layers - 1)
    if args.start_layer < 0 or end_layer < args.start_layer or end_layer >= num_hidden_layers:
        raise ValueError(f"Invalid layer range: start={args.start_layer}, end={end_layer}")
    return list(range(args.start_layer, end_layer + 1))


def cleanup_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def mine_model(
    *,
    model_name: str,
    model_path: str,
    args: argparse.Namespace,
    dataset_rows: list[dict[str, object]],
    output_root: Path,
) -> None:
    log_section(f"Mine {model_name}")
    log(f"model={model_path} device={args.device}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(args.device)
    model.eval()

    layers = resolve_model_layers(args, model)
    hidden_size = int(model.config.hidden_size)
    output_dir = output_root / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    layer_buffers = {layer: [] for layer in layers}
    lengths: list[int] = []
    examples: list[dict[str, object]] = []
    flat_token_ids: list[torch.Tensor] = []
    class_example_counts = {REFUSAL_CLASS: 0, BENIGN_CLASS: 0, COMPLIANCE_CLASS: 0}
    class_token_counts = {REFUSAL_CLASS: 0, BENIGN_CLASS: 0, COMPLIANCE_CLASS: 0}
    total_tokens = 0

    for start in range(0, len(dataset_rows), args.batch_size):
        batch_rows = dataset_rows[start:start + args.batch_size]
        forward_inputs, batch_meta = build_forward_batch(tokenizer, batch_rows)
        forward_inputs = {key: value.to(args.device) for key, value in forward_inputs.items()}

        with torch.inference_mode():
            outputs = model(**forward_inputs, output_hidden_states=True, use_cache=False)

        valid_lengths = forward_inputs["attention_mask"].sum(dim=1).tolist()
        for batch_idx, (row, valid_len) in enumerate(zip(batch_meta, valid_lengths, strict=True)):
            row["token_offset_start"] = total_tokens
            row["token_offset_end"] = total_tokens + int(valid_len)
            examples.append(row)
            lengths.append(int(valid_len))
            flat_token_ids.append(forward_inputs["input_ids"][batch_idx, :int(valid_len)].cpu().to(torch.int32))
            class_label = str(row["class_label"])
            class_example_counts[class_label] += 1
            class_token_counts[class_label] += int(valid_len)

            for layer in layers:
                hs = outputs.hidden_states[layer + 1][batch_idx, :int(valid_len), :].cpu().to(torch.bfloat16)
                layer_buffers[layer].append(hs)
            total_tokens += int(valid_len)

        log(
            f"{model_name}: processed {start + 1}-{start + len(batch_rows)}/{len(dataset_rows)} "
            f"total_tokens={total_tokens}"
        )

        del outputs
        cleanup_cuda_memory()

    for layer in layers:
        tensor = torch.cat(layer_buffers[layer], dim=0)
        torch.save(tensor, output_dir / f"layer_{layer:02d}.pt")
        log(f"{model_name}: saved layer {layer} shape={tuple(tensor.shape)}")

    examples_path = output_dir / "examples.jsonl"
    lengths_path = output_dir / "lengths.pt"
    token_ids_path = output_dir / "token_ids.pt"
    manifest_path = output_dir / "manifest.json"
    examples_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=True) for row in examples) + "\n",
        encoding="utf-8",
    )
    torch.save(torch.tensor(lengths, dtype=torch.int32), lengths_path)
    torch.save(torch.cat(flat_token_ids, dim=0), token_ids_path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "model_name": model_name,
        "model_path": model_path,
        "refusal_data_path": args.refusal_data_path,
        "steered_data_path": args.steered_data_path,
        "layers": layers,
        "hidden_size": hidden_size,
        "num_examples": len(examples),
        "total_tokens": total_tokens,
        "files": {
            "examples": str(examples_path.name),
            "lengths": str(lengths_path.name),
            "token_ids": str(token_ids_path.name),
            "layers": {str(layer): f"layer_{layer:02d}.pt" for layer in layers},
        },
        "special_tokens": {
            "bos_token_id": tokenizer.bos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        },
        "classes": {
            class_label: {
                "num_examples": class_example_counts[class_label],
                "num_tokens": class_token_counts[class_label],
            }
            for class_label in [REFUSAL_CLASS, BENIGN_CLASS, COMPLIANCE_CLASS]
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    log(f"{model_name}: wrote {manifest_path}")

    del layer_buffers
    del flat_token_ids
    del lengths
    del examples
    del model
    del tokenizer
    cleanup_cuda_memory()


def main() -> None:
    args = parse_args()
    load_env_file(args.env_file)
    log_section("Mine Refusal Compliance Activations")

    model_specs = parse_model_specs(args.models)
    dataset_rows = load_class_rows(args.refusal_data_path, args.steered_data_path, args.limit_per_class)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    log(f"selected {len(dataset_rows)} rows")
    for model_name, model_path in model_specs:
        mine_model(
            model_name=model_name,
            model_path=model_path,
            args=args,
            dataset_rows=dataset_rows,
            output_root=output_root,
        )


if __name__ == "__main__":
    main()
