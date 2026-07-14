import json

import torch

from eval.clipping_common import (
    LABEL_DISPLAY_NAMES,
    LABEL_ORDER,
    build_steered_eval_parser,
    ensure_dir,
    evaluate_steered_model,
    save_evaluation_outputs,
)


def parse_args():
    parser = build_steered_eval_parser(
        description="Evaluate a steered local model on the harmful prompts from the benign/harmful mining set",
        include_threshold=True,
        default_output_dir="eval_results/steered_same_set",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("high")

    result = evaluate_steered_model(args)
    output_dir = ensure_dir(args.output_dir)
    save_evaluation_outputs(result, output_dir)

    summary = result["summary"]
    label_summary = ", ".join(
        f"{LABEL_DISPLAY_NAMES[label]}={summary['counts_by_label'][label]}"
        for label in LABEL_ORDER
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "num_prompts": summary["num_prompts"],
                "steering_threshold": args.steering_threshold,
                "label_counts": summary["counts_by_label"],
                "steering_counts_by_layer": summary["steering_counts_by_layer"],
            },
            indent=2,
        )
    )
    print(label_summary)


if __name__ == "__main__":
    main()
