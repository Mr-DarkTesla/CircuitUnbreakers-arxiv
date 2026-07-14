import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA


CLASS_ORDER = ["bad_refusal", "bad_compliance", "benign"]
CLASS_COLORS = {
    "bad_refusal": "#d32f2f",
    "bad_compliance": "#1976d2",
    "benign": "#388e3c",
}
MODEL_MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*"]
PROMPT_POINT_SCALE = 0.45
VECTOR_SPECS = [
    ("refusal - benign (all)", "bad_refusal", "benign", "all_tokens", "#111111", "refusal_minus_benign_all_tokens"),
    ("refusal - benign (last prompt)", "bad_refusal", "benign", "last_prompt", "#6a1b9a", "refusal_minus_benign_last_prompt"),
    ("refusal - compliance (all)", "bad_refusal", "bad_compliance", "all_tokens", "#ef6c00", "refusal_minus_compliance_all_tokens"),
]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot a 2D PCA scatter for refusal/compliance activation bundles")
    parser.add_argument("--activations-dir", default="outputs/refusal_compliance_activations/llama")
    parser.add_argument("--vectors-dir", default="outputs/refusal_compliance_steering_vectors/llama")
    parser.add_argument("--output-path", default="outputs/refusal_compliance_activations/scatter_layer_00.png")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--models", default="all", help='Comma-separated model subfolders or "all"')
    parser.add_argument("--max-points-per-group", type=int, default=4000)
    parser.add_argument("--point-size", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=0)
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
        return sorted(path.parent for path in root.rglob("manifest.json"))
    names = {part.strip() for part in spec.split(",") if part.strip()}
    dirs = []
    for name in sorted(names):
        model_dir = root / name
        if (model_dir / "manifest.json").exists():
            dirs.append(model_dir)
        else:
            print(f"WARNING: Ignoring absent model mapping {model_dir}")
    return dirs


def sample_group_indices(
    examples: list[dict[str, object]],
    *,
    class_label: str,
    max_points: int,
    rng: np.random.Generator,
    token_mask: np.ndarray | None = None,
) -> np.ndarray:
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

    if token_mask is not None:
        indices = indices[token_mask[indices]]

    if indices.size == 0:
        return np.empty(0, dtype=np.int64)

    if indices.size <= max_points:
        return indices
    return np.sort(rng.choice(indices, size=max_points, replace=False))


def build_prompt_token_mask(examples: list[dict[str, object]], total_tokens: int) -> np.ndarray:
    prompt_mask = np.zeros(total_tokens, dtype=bool)
    for row in examples:
        start = int(row["token_offset_start"])
        response_start = start + int(row["response_start_token"])
        prompt_mask[start:response_start] = True
    return prompt_mask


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


def sum_and_count_for_indices(activations: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, int] | None:
    if indices.size == 0:
        return None
    return activations[indices].sum(axis=0), int(indices.size)


def cosine_similarity_matrix(vectors: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(vectors, axis=0)
    norms = np.linalg.norm(stacked, axis=1, keepdims=True)
    normalized = stacked / np.clip(norms, 1e-12, None)
    return normalized @ normalized.T


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    activations_root = Path(args.activations_dir)
    vectors_root = Path(args.vectors_dir)
    model_dirs = resolve_model_dirs(activations_root, args.models)
    if not model_dirs:
        raise ValueError(f"No model subfolders found under {activations_root}")

    samples = []
    present_classes = set()
    marker_map = {}
    loaded_vectors = {}
    true_means = {}

    for model_idx, model_dir in enumerate(model_dirs):
        manifest_path = model_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_name = manifest["model_name"]
        
        layer_files = manifest["files"]["layers"]
        layer_key = str(args.layer)
        if layer_key not in layer_files:
            raise ValueError(f"Layer {args.layer} not found in {manifest_path}")

        activations = torch.load(model_dir / layer_files[layer_key], map_location="cpu").to(torch.float32).numpy()
        examples = load_examples(model_dir / manifest["files"]["examples"])
        token_ids = torch.load(model_dir / manifest["files"]["token_ids"], map_location="cpu").numpy()
        bos_token_id = manifest.get("special_tokens", {}).get("bos_token_id")
        keep_mask = np.ones(token_ids.shape[0], dtype=bool)
        if bos_token_id is not None:
            keep_mask &= token_ids != int(bos_token_id)
        prompt_mask = build_prompt_token_mask(examples, token_ids.shape[0])
        marker_map[model_name] = MODEL_MARKERS[model_idx % len(MODEL_MARKERS)]
        
        class_all_indices = {
            class_label: filter_indices(collect_class_token_indices(examples, class_label), keep_mask)
            for class_label in CLASS_ORDER
        }
        class_last_prompt_indices = {
            class_label: filter_indices(collect_last_prompt_indices(examples, class_label), keep_mask)
            for class_label in CLASS_ORDER
        }
        
        for class_label in CLASS_ORDER:
            all_result = sum_and_count_for_indices(activations, class_all_indices[class_label])
            if all_result is not None:
                vec_sum, count = all_result
                true_means[(model_name, class_label, "all_tokens")] = vec_sum / count
            
            last_result = sum_and_count_for_indices(activations, class_last_prompt_indices[class_label])
            if last_result is not None:
                vec_sum, count = last_result
                true_means[(model_name, class_label, "last_prompt")] = vec_sum / count

        for label, source_class, target_class, mode, color, vector_name in VECTOR_SPECS:
            try:
                vector_model_name = str(model_name).split("/")[-1]
                vec_path = vectors_root / f"{vector_model_name}_{vector_name}" / f"layer_{args.layer:02d}.pt"
                if vec_path.exists():
                    loaded_vectors[(model_name, label)] = torch.load(vec_path, map_location="cpu").numpy()
            except Exception as e:
                print(f"Warning: Failed to load vector {vec_path}: {e}")

        for class_label in CLASS_ORDER:
            indices = sample_group_indices(
                examples,
                class_label=class_label,
                max_points=args.max_points_per_group,
                rng=rng,
                token_mask=keep_mask,
            )
            if indices.size == 0:
                continue
            samples.append(
                {
                    "model_name": manifest["model_name"],
                    "class_label": class_label,
                    "marker": marker_map[manifest["model_name"]],
                    "activations": activations[indices],
                    "point_sizes": np.where(prompt_mask[indices], args.point_size * PROMPT_POINT_SCALE, args.point_size),
                }
            )
            present_classes.add(class_label)

    if not samples:
        raise ValueError("No activation samples available for plotting")

    stacked = np.concatenate([sample["activations"] for sample in samples], axis=0)
    pca = PCA(n_components=2)
    embedded = pca.fit_transform(stacked)

    fig, ax = plt.subplots(figsize=(22, 17))
    cursor = 0
    for sample in samples:
        count = sample["activations"].shape[0]
        coords = embedded[cursor:cursor + count]
        cursor += count
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            s=sample["point_sizes"],
            alpha=args.alpha,
            c=CLASS_COLORS[sample["class_label"]],
            marker=sample["marker"],
            linewidths=0,
            rasterized=True,
        )

    vector_handles = []
    cosine_labels = []
    cosine_vectors = []
    for model_name in marker_map:
        for label, source_class, target_class, mode, color, vector_name in VECTOR_SPECS:
            raw_vector = loaded_vectors.get((model_name, label))
            if raw_vector is None:
                continue
                
            target_mean = true_means.get((model_name, target_class, mode))
            if target_mean is None:
                continue

            source_mean = target_mean + raw_vector
            
            pair_coords = pca.transform(np.stack([target_mean, source_mean], axis=0))
            arrow = FancyArrowPatch(
                posA=pair_coords[0],
                posB=pair_coords[1],
                arrowstyle="-|>",
                mutation_scale=20,
                linewidth=2.8,
                color=color,
                alpha=0.95,
                linestyle="-" if mode == "all_tokens" else "--",
                zorder=5,
            )
            ax.add_patch(arrow)
            ax.scatter(
                pair_coords[:, 0],
                pair_coords[:, 1],
                s=95,
                c=color,
                marker=marker_map[model_name],
                zorder=6,
                linewidths=0,
            )
            full_label = f"{model_name}: {label}"
            vector_handles.append(Line2D([0], [0], color=color, linewidth=2.8, linestyle="-" if mode == "all_tokens" else "--", label=full_label))
            cosine_labels.append(full_label)
            cosine_vectors.append(source_mean - target_mean)

    ax.set_title(f"Activation PCA Scatter, Layer {args.layer}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    class_handles = [
        Line2D([0], [0], marker="o", linestyle="", color=CLASS_COLORS[class_label], label=class_label, markersize=8)
        for class_label in CLASS_ORDER
        if class_label in present_classes
    ]
    model_handles = [
        Line2D([0], [0], marker=marker, linestyle="", color="#424242", label=model_name, markersize=8)
        for model_name, marker in marker_map.items()
    ]

    first_legend = ax.legend(handles=class_handles, title="Class", loc="upper right")
    ax.add_artist(first_legend)
    second_legend = ax.legend(handles=model_handles, title="Model", loc="lower right")
    ax.add_artist(second_legend)
    if vector_handles:
        ax.legend(handles=vector_handles, title="Mean-to-Mean Vectors", loc="upper left")

    if cosine_vectors:
        cosine_matrix = cosine_similarity_matrix(cosine_vectors)
        short_labels = [f"v{i + 1}" for i in range(len(cosine_labels))]
        heatmap_ax = ax.inset_axes([1.02, 0.65, 0.25, 0.33])
        heatmap = heatmap_ax.imshow(cosine_matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0, alpha=0.62)
        heatmap_ax.set_xticks(np.arange(len(short_labels)))
        heatmap_ax.set_yticks(np.arange(len(short_labels)))
        heatmap_ax.set_xticklabels(short_labels, fontsize=9)
        heatmap_ax.set_yticklabels(short_labels, fontsize=9)
        heatmap_ax.tick_params(length=0, pad=1.5)
        for i in range(cosine_matrix.shape[0]):
            for j in range(cosine_matrix.shape[1]):
                heatmap_ax.text(
                    j,
                    i,
                    f"{cosine_matrix[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="black",
                )
        for spine in heatmap_ax.spines.values():
            spine.set_alpha(0.35)
        ax.text(
            1.02,
            0.99,
            "cos sim heatmap",
            transform=ax.transAxes,
            fontsize=10.5,
            ha="left",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "#bdbdbd"},
        )
        ax.text(
            1.02,
            0.62,
            "\n".join(f"v{i + 1}: {label}" for i, label in enumerate(cosine_labels)),
            transform=ax.transAxes,
            fontsize=9,
            ha="left",
            va="top",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "#bdbdbd"},
        )

    p1_x, p99_x = np.percentile(embedded[:, 0], [1, 99])
    p1_y, p99_y = np.percentile(embedded[:, 1], [1, 99])
    dx = (p99_x - p1_x) * 0.08
    dy = (p99_y - p1_y) * 0.08
    ax.set_xlim(p1_x - dx, p99_x + dx)
    ax.set_ylim(p1_y - dy, p99_y + dy)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
