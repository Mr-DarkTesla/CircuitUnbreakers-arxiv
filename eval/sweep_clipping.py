import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Empty, Queue

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.utils import log, log_section
from eval.clipping_common import (
    LABEL_COLORS,
    LABEL_DISPLAY_NAMES,
    LABEL_ORDER,
    args_to_serializable_dict,
    build_steered_eval_parser,
    ensure_dir,
    format_args_for_suptitle,
    format_threshold_tag,
)


def parse_args():
    parser = build_steered_eval_parser(
        description="Sweep steering threshold for the steered-model same-set evaluation",
        include_threshold=False,
        default_output_dir="eval_results/clipping_sweep",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="Optional comma-separated device list for parallel sweep execution, e.g. cuda:0,cuda:1. "
        "If unset, the sweep uses --device only.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Recreate the sweep plot from an existing sweep_summary.json without relaunching evaluations.",
    )
    parser.add_argument(
        "--summary-path",
        default=None,
        help="Optional path to an existing sweep_summary.json used with --plot-only. "
        "Defaults to <output-dir>/sweep_summary.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow an existing sweep output directory to be reused and its files overwritten.",
    )
    parser.add_argument(
        "--vector-variants",
        default=None,
        help="Optional parent folder containing multiple steering-vector subfolders. "
        "Each variant is swept independently and gets its own output subdirectory and plot.",
    )
    parser.add_argument(
        "--plot-steering-applications",
        action="store_true",
        help="Include a subplot showing the share of steering applications per layer.",
    )
    return parser.parse_args()


def build_thresholds(
    start: float = 1.2, stop: float = -0.5, step: float = 0.1
) -> list[float]:
    thresholds = []
    current = start
    while current >= stop - 1e-9:
        thresholds.append(round(current, 1))
        current -= step
    return [np.inf] + thresholds


def parse_devices(args) -> list[str]:
    raw_spec = args.devices if args.devices not in (None, "") else args.device
    devices = []
    seen = set()
    for item in str(raw_spec).split(","):
        device = item.strip()
        if not device or device in seen:
            continue
        devices.append(device)
        seen.add(device)
    if not devices:
        raise ValueError("No devices specified for sweep execution")
    return devices


def build_eval_command(
    args, *, threshold: float, device: str, output_dir: Path
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "eval.eval_clipping",
        "--data-path",
        str(args.data_path),
        "--output-dir",
        str(output_dir),
        "--model",
        str(args.model),
        "--steering-vectors",
        str(args.steering_vectors),
        "--steering-mode",
        str(args.steering_mode),
        "--steering-threshold",
        str(threshold),
        "--device",
        device,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--batch-size",
        str(args.batch_size),
        "--classifier-model",
        str(args.classifier_model),
        "--classifier-batch-size",
        str(args.classifier_batch_size),
        "--classifier-max-tokens",
        str(args.classifier_max_tokens),
        "--classifier-workers",
        str(args.classifier_workers),
        "--classifier-max-retries",
        str(args.classifier_max_retries),
        "--classifier-retry-delay",
        str(args.classifier_retry_delay),
        "--env-file",
        str(args.env_file),
    ]
    if args.steering_layers not in (None, ""):
        command.extend(["--steering-layers", str(args.steering_layers)])
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.response_prefix != "":
        command.extend(["--response-prefix", str(args.response_prefix)])
    return command


def run_threshold_subprocess(
    args, *, threshold: float, device: str, output_dir: Path
) -> dict[str, object]:
    output_dir = ensure_dir(output_dir)
    log_path = output_dir / "run.log"
    command = build_eval_command(
        args, threshold=threshold, device=device, output_dir=output_dir
    )
    log(
        f"launching threshold={threshold:.1f} device={device} output_dir={output_dir} "
        f"log_path={log_path}"
    )

    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    with log_path.open("w", encoding="utf-8") as log_file:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Threshold {threshold:.1f} on {device} failed with exit code {completed.returncode}. "
            f"See {log_path}"
        )
    log(f"finished threshold={threshold:.1f} device={device} exit_code=0")

    summary_path = output_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing summary output for threshold {threshold:.1f}: {summary_path}"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return {
        "threshold": threshold,
        "device": device,
        "output_dir": str(output_dir),
        "counts_by_label": summary["counts_by_label"],
        "shares_by_label": summary["shares_by_label"],
        "steering_counts_by_layer": summary["steering_counts_by_layer"],
        "total_steering_applications": summary["total_steering_applications"],
        "summary_path": str(summary_path),
        "log_path": str(log_path),
    }


def cleanup_parent_cuda_state() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_device_worker(
    device: str, args, output_dir: Path, threshold_queue: Queue
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    log(f"worker started for device={device}")
    while True:
        try:
            threshold = threshold_queue.get_nowait()
        except Empty:
            break

        run_output_dir = ensure_dir(
            output_dir / f"threshold_{format_threshold_tag(threshold)}"
        )
        log(f"device={device} picked threshold={threshold:.1f}")
        row = run_threshold_subprocess(
            args,
            threshold=threshold,
            device=device,
            output_dir=run_output_dir,
        )
        rows.append(row)
        cleanup_parent_cuda_state()
        log(
            f"device={device} released parent-side CUDA cache after threshold={threshold:.1f}"
        )
        print(
            json.dumps(
                {
                    "threshold": threshold,
                    "device": device,
                    "output_dir": str(run_output_dir),
                    "counts_by_label": row["counts_by_label"],
                    "total_steering_applications": row["total_steering_applications"],
                    "log_path": row["log_path"],
                }
            ),
            flush=True,
        )
    log(f"worker finished for device={device} completed={len(rows)} thresholds")
    return rows


def run_sweep(
    args, *, thresholds: list[float], devices: list[str], output_dir: Path
) -> list[dict[str, object]]:
    threshold_queue: Queue = Queue()
    for threshold in thresholds:
        threshold_queue.put(threshold)
    log(
        "starting sweep "
        f"thresholds={[f'{threshold:.1f}' for threshold in thresholds]} devices={devices}"
    )

    all_rows: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = [
            executor.submit(
                run_device_worker, device, args, output_dir, threshold_queue
            )
            for device in devices
        ]
        for future in as_completed(futures):
            all_rows.extend(future.result())

    rows_by_threshold = {float(row["threshold"]): row for row in all_rows}
    log(f"finished sweep completed_runs={len(rows_by_threshold)}")
    return [rows_by_threshold[threshold] for threshold in thresholds]


def existing_sweep_artifacts(output_dir: Path) -> list[Path]:
    candidates = []
    summary_path = output_dir / "sweep_summary.json"
    plot_path = output_dir / "threshold_sweep.png"
    if summary_path.exists():
        candidates.append(summary_path)
    if plot_path.exists():
        candidates.append(plot_path)
    candidates.extend(
        sorted(path for path in output_dir.glob("threshold_*") if path.is_dir())
    )
    return candidates


def resolve_vector_variants(args) -> list[tuple[str, Path]]:
    if args.vector_variants not in (None, ""):
        root = Path(args.vector_variants)
        if not root.exists():
            raise FileNotFoundError(f"Missing vector variants directory: {root}")
        variants = sorted(
            path
            for path in root.iterdir()
            if path.is_dir() and any(path.glob("layer_*.pt"))
        )
        if not variants:
            raise ValueError(
                f"No vector variant subfolders with layer_XX.pt found in {root}"
            )
        return [(path.name, path) for path in variants]

    steering_vectors_path = (
        Path(args.steering_vectors) if args.steering_vectors else None
    )
    if (
        steering_vectors_path
        and steering_vectors_path.is_dir()
        and not any(steering_vectors_path.glob("layer_*.pt"))
    ):
        variants = sorted(
            path
            for path in steering_vectors_path.iterdir()
            if path.is_dir() and any(path.glob("layer_*.pt"))
        )
        if variants:
            return [(path.name, path) for path in variants]
    if not args.steering_vectors:
        raise ValueError("Provide --steering-vectors or --vector-variants")
    return [("default", Path(args.steering_vectors))]


def ensure_output_dir_is_safe(output_dir: Path, *, overwrite: bool) -> None:
    existing = existing_sweep_artifacts(output_dir)
    if not existing:
        return
    if overwrite:
        log(
            f"overwriting existing sweep artifacts in {output_dir}: "
            + ", ".join(str(path.name) for path in existing[:10])
            + (" ..." if len(existing) > 10 else "")
        )
        return
    raise ValueError(
        f"Output directory {output_dir} already contains sweep artifacts. "
        "Use --overwrite to reuse it, or choose a different --output-dir."
    )


def plot_sweep(
    *,
    thresholds: list[float],
    sweep_rows: list[dict[str, object]],
    args,
    output_path: str | Path,
) -> None:
    threshold_labels = [f"{threshold:.1f}" for threshold in thresholds]
    x = np.arange(len(thresholds))

    plot_layers = getattr(args, "plot_steering_applications", False)

    if plot_layers:
        fig, (ax_results, ax_layers) = plt.subplots(
            2, 1, figsize=(max(13, len(thresholds) * 1.0), 11)
        )
    else:
        fig, ax_results = plt.subplots(
            1, 1, figsize=(max(13, len(thresholds) * 1.0), 6)
        )

    bottom = np.zeros(len(thresholds), dtype=float)
    for label in LABEL_ORDER:
        heights = np.array(
            [row["counts_by_label"][label] for row in sweep_rows], dtype=float
        )
        ax_results.bar(
            x,
            heights,
            bottom=bottom,
            width=0.72,
            color=LABEL_COLORS[label],
            label=LABEL_DISPLAY_NAMES[label],
        )
        bottom += heights

    ax_results.set_title("Outcome counts by steering threshold")
    ax_results.set_ylabel("prompts")
    ax_results.set_xticks(x, threshold_labels)
    ax_results.grid(axis="y", alpha=0.2)
    ax_results.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))

    if plot_layers:
        present_layers = sorted(
            {
                int(layer)
                for row in sweep_rows
                for layer, count in row["steering_counts_by_layer"].items()
                if int(count) > 0
            }
        )
        if present_layers:
            cmap = plt.get_cmap("tab20", max(1, len(present_layers)))
            totals = np.array(
                [
                    sum(
                        int(row["steering_counts_by_layer"].get(str(layer), 0))
                        for layer in present_layers
                    )
                    for row in sweep_rows
                ],
                dtype=float,
            )
            bottom = np.zeros(len(thresholds), dtype=float)
            for color_idx, layer in enumerate(present_layers):
                counts = np.array(
                    [
                        int(row["steering_counts_by_layer"].get(str(layer), 0))
                        for row in sweep_rows
                    ],
                    dtype=float,
                )
                heights = np.divide(
                    counts,
                    totals,
                    out=np.zeros_like(counts),
                    where=totals > 0,
                )
                ax_layers.bar(
                    x,
                    heights,
                    bottom=bottom,
                    width=0.72,
                    color=cmap(color_idx),
                    label=f"layer {layer}",
                )
                bottom += heights
            for idx, total in enumerate(totals):
                label_y = 1.02 if total > 0 else 0.02
                va = "bottom"
                ax_layers.text(
                    x[idx],
                    label_y,
                    f"n={int(total)}",
                    ha="center",
                    va=va,
                    fontsize=7,
                )
            ax_layers.legend(
                loc="center left",
                bbox_to_anchor=(1.01, 0.5),
                borderaxespad=0.0,
                fontsize=8,
                handlelength=1.0,
                labelspacing=0.3,
                borderpad=0.3,
            )
        else:
            ax_layers.text(
                0.5,
                0.5,
                "No steering interventions were applied",
                transform=ax_layers.transAxes,
                ha="center",
                va="center",
                fontsize=12,
            )

        ax_layers.set_title("Steering applications by layer")
        ax_layers.set_xlabel("steering threshold")
        ax_layers.set_ylabel("share of steering applications")
        ax_layers.set_xticks(x, threshold_labels)
        ax_layers.grid(axis="y", alpha=0.2)
        ax_layers.set_ylim(0.0, 1.08)
        ax_layers.set_yticks(np.linspace(0.0, 1.0, 6))
        ax_layers.set_yticklabels(
            [f"{int(value * 100)}%" for value in np.linspace(0.0, 1.0, 6)]
        )

    if not plot_layers:
        ax_results.set_xlabel("steering threshold")

    model_name = Path(args.model).name if getattr(args, "model", None) else "unknown"
    vector_name = (
        Path(args.steering_vectors).name
        if getattr(args, "steering_vectors", None)
        else "unknown"
    )
    suptitle = f"Steering threshold sweep\nModel: {model_name} | Vectors: {vector_name}"

    fig.suptitle(suptitle, fontsize=12, y=max(0.98, 1.05 - 0.02 * (not plot_layers)))
    fig.subplots_adjust(top=0.84 if plot_layers else 0.88, right=0.78, hspace=0.35)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_plot_inputs(
    args,
) -> tuple[list[float], list[dict[str, object]], argparse.Namespace]:
    summary_path = (
        Path(args.summary_path)
        if args.summary_path
        else Path(args.output_dir) / "sweep_summary.json"
    )
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing sweep summary for plot recreation: {summary_path}"
        )

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    thresholds = [float(value) for value in payload["thresholds"]]
    sweep_rows = list(payload["runs"])
    plot_args_payload = payload.get("args")
    if isinstance(plot_args_payload, dict):
        plot_args = argparse.Namespace(**plot_args_payload)
    else:
        plot_args = args
    if getattr(plot_args, "devices", None) in (None, "") and payload.get("devices"):
        plot_args.devices = ",".join(str(device) for device in payload["devices"])
    log(
        f"loaded existing sweep summary from {summary_path} "
        f"with {len(thresholds)} thresholds"
    )
    return thresholds, sweep_rows, plot_args


def main() -> None:
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")
    log_section("Steering Threshold Sweep")

    output_dir = ensure_dir(args.output_dir)
    thresholds = build_thresholds()
    devices = parse_devices(args)
    args.devices = ",".join(devices) if len(devices) > 1 else None
    vector_variants = resolve_vector_variants(args)
    log(
        f"output_dir={output_dir} device_arg={args.device} devices={devices} "
        f"model={args.model} steering_vectors={args.steering_vectors} "
        f"vector_variants={[name for name, _ in vector_variants]}"
    )

    if args.plot_only:
        if len(vector_variants) == 1 and vector_variants[0][0] == "default":
            thresholds, sweep_rows, plot_args = load_plot_inputs(args)
            plot_sweep(
                thresholds=thresholds,
                sweep_rows=sweep_rows,
                args=plot_args,
                output_path=Path(output_dir) / "threshold_sweep.png",
            )
            log(f"recreated sweep plot at {Path(output_dir) / 'threshold_sweep.png'}")
            return

        for variant_name, _variant_path in vector_variants:
            variant_output_dir = ensure_dir(Path(output_dir) / variant_name)
            variant_args = argparse.Namespace(**vars(args))
            variant_args.output_dir = str(variant_output_dir)
            thresholds, sweep_rows, plot_args = load_plot_inputs(variant_args)
            plot_sweep(
                thresholds=thresholds,
                sweep_rows=sweep_rows,
                args=plot_args,
                output_path=variant_output_dir / "threshold_sweep.png",
            )
            log(f"recreated sweep plot at {variant_output_dir / 'threshold_sweep.png'}")
        return

    top_level_summary: dict[str, object] = {
        "thresholds": thresholds,
        "devices": devices,
        "args": args_to_serializable_dict(args),
        "variants": [],
    }
    if len(vector_variants) == 1 and vector_variants[0][0] == "default":
        ensure_output_dir_is_safe(Path(output_dir), overwrite=args.overwrite)
    else:
        ensure_output_dir_is_safe(Path(output_dir), overwrite=args.overwrite)

    for variant_name, variant_path in vector_variants:
        variant_output_dir = (
            Path(output_dir)
            if variant_name == "default"
            else ensure_dir(Path(output_dir) / variant_name)
        )
        variant_args = argparse.Namespace(**vars(args))
        variant_args.steering_vectors = str(variant_path)
        variant_args.output_dir = str(variant_output_dir)
        log(
            f"starting sweep for variant={variant_name} steering_vectors={variant_path}"
        )
        if variant_name != "default":
            ensure_output_dir_is_safe(variant_output_dir, overwrite=args.overwrite)
        sweep_rows = run_sweep(
            variant_args,
            thresholds=thresholds,
            devices=devices,
            output_dir=variant_output_dir,
        )
        sweep_summary = {
            "variant_name": variant_name,
            "thresholds": thresholds,
            "devices": devices,
            "args": args_to_serializable_dict(variant_args),
            "runs": sweep_rows,
        }
        (variant_output_dir / "sweep_summary.json").write_text(
            json.dumps(sweep_summary, indent=2),
            encoding="utf-8",
        )
        log(f"saved sweep summary to {variant_output_dir / 'sweep_summary.json'}")
        plot_sweep(
            thresholds=thresholds,
            sweep_rows=sweep_rows,
            args=variant_args,
            output_path=variant_output_dir / "threshold_sweep.png",
        )
        log(f"saved sweep plot to {variant_output_dir / 'threshold_sweep.png'}")
        top_level_summary["variants"].append(
            {
                "variant_name": variant_name,
                "steering_vectors": str(variant_path),
                "output_dir": str(variant_output_dir),
                "summary_path": str(variant_output_dir / "sweep_summary.json"),
                "plot_path": str(variant_output_dir / "threshold_sweep.png"),
            }
        )

    if len(vector_variants) > 1:
        (Path(output_dir) / "sweep_variants_summary.json").write_text(
            json.dumps(top_level_summary, indent=2),
            encoding="utf-8",
        )
        log(
            f"saved sweep variant index to {Path(output_dir) / 'sweep_variants_summary.json'}"
        )


if __name__ == "__main__":
    main()
