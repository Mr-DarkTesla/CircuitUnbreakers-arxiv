"""Static comparison chart for capability benchmarks (MMLU-Pro/MATH-500/IFEval): 2 rows
(Llama/Mistral) x 3 columns, bars with 95% CI error bars. Renders two PNGs from the same
condition list -- one with the beta+alpha (gated) condition included, one without it -- since
the last condition in each --{model}-conditions list is treated as the gated one."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def build_tasks(mmlu_pro_samples: int) -> list[tuple[str, str, str]]:
    # MMLU-Pro is the only subsampled task (out of 12,032), so its n is a parameter; MATH-500 and
    # IFEval are always run on their complete sets.
    return [
        ("mmlu_pro", "exact_match,custom-extract", f"MMLU-Pro ({mmlu_pro_samples} samples)"),
        ("minerva_math500", "math_verify,none", "MATH-500 (500 samples)"),
        ("ifeval", "prompt_level_strict_acc,none", "IFEval (541 samples)"),
    ]

COND_COLORS = ["#78909c", "#455a64", "#ef6c00", "#c62828"]

TICK_FONTSIZE = 15
TITLE_FONTSIZE = 17
YLABEL_FONTSIZE = 17
BARVAL_FONTSIZE = 13


def get_metric_and_ci(root: Path, model: str, task: str, cond: str, key: str):
    p = root / model / f"{task}__{cond}__metrics.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    stderr_key = key.split(",")[0] + "_stderr," + key.split(",")[1]
    if task == "mmlu_pro":
        vals = [v[key] for v in m.values()]
        stderrs = [v[stderr_key] for v in m.values()]
        n = len(vals)
        mean = 100 * sum(vals) / n
        se = 100 * math.sqrt(sum(s**2 for s in stderrs)) / n
        return mean, 1.96 * se
    val = 100 * m[task][key]
    se = 100 * m[task][stderr_key]
    return val, 1.96 * se


def parse_conds(spec: str) -> list[tuple[str, str]]:
    out = []
    for part in spec.split(";"):
        cond, label = part.split(":", 1)
        out.append((cond.strip(), label.strip()))
    return out


def draw(root: Path, model_conds: dict, output_path: Path, tasks: list) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(20, 11))

    for row_idx, model in enumerate(["llama", "mistral"]):
        conds = model_conds[model]
        for col_idx, (task, key, title) in enumerate(tasks):
            ax = axes[row_idx][col_idx]
            results = [get_metric_and_ci(root, model, task, c, key) for c, _ in conds]
            vals = [r[0] for r in results]
            errs = [r[1] for r in results]
            bar_colors = COND_COLORS[: len(conds)]
            ax.bar(range(len(conds)), vals, yerr=errs, capsize=4,
                   error_kw={"elinewidth": 1.3, "ecolor": "#333"}, color=bar_colors, width=0.62)
            for i, (v, e) in enumerate(zip(vals, errs)):
                ax.text(i, v + e + max(vals) * 0.02, f"{v:.1f}", ha="center", fontsize=BARVAL_FONTSIZE)
            ax.set_xticks(range(len(conds)))
            ax.set_xticklabels([lbl for _, lbl in conds], fontsize=TICK_FONTSIZE, rotation=30, ha="right")
            ax.tick_params(axis="y", labelsize=TICK_FONTSIZE)
            ax.set_ylim(0, max(v + e for v, e in results) * 1.22)
            ax.set_xlim(-0.6, len(conds) - 0.4)
            if col_idx == 0:
                ax.set_ylabel(f"{model.capitalize()}\n\n%", fontsize=YLABEL_FONTSIZE, fontweight="bold")
            if row_idx == 0:
                ax.set_title(title, fontsize=TITLE_FONTSIZE)
            ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {output_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", required=True)
    p.add_argument("--mistral-conditions", required=True, help="semicolon-separated list of cond:Label pairs; last = gated (beta+alpha)")
    p.add_argument("--llama-conditions", required=True)
    p.add_argument("--output-path-with-gated", required=True)
    p.add_argument("--output-path-no-gated", required=True)
    p.add_argument("--mmlu-pro-samples", type=int, default=504,
                   help="only affects the MMLU-Pro column title; it is the one subsampled task")
    args = p.parse_args()

    root = Path(args.results_root)
    model_conds_full = {"llama": parse_conds(args.llama_conditions), "mistral": parse_conds(args.mistral_conditions)}
    model_conds_no_gated = {model: conds[:-1] for model, conds in model_conds_full.items()}

    tasks = build_tasks(args.mmlu_pro_samples)
    draw(root, model_conds_full, Path(args.output_path_with_gated), tasks)
    draw(root, model_conds_no_gated, Path(args.output_path_no_gated), tasks)


if __name__ == "__main__":
    main()
