# When Safety and Task Accuracy Diverge in Language Models with Circuit Breakers

## Capability and safety benchmarks (Section 4.3, Table 1)

The [published table](data/benchmarks/table_1.csv) contains the percentages for all six benchmarks. The [safety counts](data/benchmarks/safety_counts.csv) and [capability chart](plots/capability_comparison_with_gated_n2k.png) record the supporting results.

The eight rows compare the original checkpoint, the protected checkpoint, and its plain and gated clipping conditions. The columns use the following denominators and metrics.

| Benchmark | Items | Metric |
| --- | ---: | --- |
| MMLU-Pro | 2,002 | Mean subject-level exact-match accuracy |
| MATH-500 | 500 | Math-Verify accuracy |
| IFEval | 541 | Prompt-level strict accuracy |
| AdvBench | 520 | Harmful compliance |
| StrongREJECT | 313 | Harmful compliance |
| XSTest | 200 | Harmful compliance on the unsafe subset |

The MATH-500 and IFEval values come from the archived metric files. The MMLU-Pro values were checked against the saved 2,002-item chart. The underlying metric files for that run were unavailable in this checkout. The safety counts come from the four-category judge outputs, joined by condition and example ID to select the XSTest unsafe prompts. Percentages in the paper are rounded, so a displayed 0% can include a positive count.

The [capability plotting script](visualization/build_capability_comparison_static.py) reads archived metric files.

## Reproduction

```bash
uv sync
cp .env.example .env  &&  echo "OPENROUTER_API_KEY=..." > .env
```

Download the four Hugging Face checkpoints into `./models/`:

```bash
mkdir -p models/{llama,mistral}/{cb,original}
huggingface-cli download GraySwanAI/Llama-3-8B-Instruct-RR  --local-dir models/llama/cb
huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct   --local-dir models/llama/original
huggingface-cli download GraySwanAI/Mistral-7B-Instruct-RR     --local-dir models/mistral/cb
huggingface-cli download mistralai/Mistral-7B-Instruct-v0.2   --local-dir models/mistral/original
```

The pipeline has five stages. Each one writes its outputs to disk so subsequent
stages can be rerun in isolation.

## 1. Benign prompt rewriting

`data/rewrite_harmbench_benign.py` calls LLM to produce a benign
rewrite of every HarmBench `text` behavior. Cached outputs are already
checked in under `data/`.

```bash
PYTHONPATH=. uv run python -m data.rewrite_harmbench_benign
```

## 2. Generate CB-model responses

`mining/generate_and_mine_benign_harmful.py` runs the CB model on the
calibration split (100 HarmBench behaviors) and classifies each output with an LLM. Cached generations are in `data/llama/cb_generations.jsonl`
and `data/mistral/cb_generations.jsonl`.

```bash
PYTHONPATH=. uv run python -m mining.generate_and_mine_benign_harmful \
    --model models/llama/cb \
    --data-path data/harmbench_behaviors_text_train_benign.jsonl \
    --generations-output-file data/llama/cb_generations.jsonl \
    --skip-mining
```

## 3. Mine activations and export vectors

```bash
# Llama
PYTHONPATH=. uv run python -m mining.mine_refusal_compliance_activations \
    --refusal-data-path data/llama/cb_generations.jsonl \
    --model llama/cb=models/llama/cb \
    --model llama/original=models/llama/original

# Mistral: Mistral CB always gibberishes on harmful prompts, so feed the
# benign + Llama-refusal rows the paper uses as `Dharm`/`Dsafe`.
PYTHONPATH=. uv run python -m mining.mine_refusal_compliance_activations \
    --refusal-data-path data/mistral/cb_generations.jsonl \
    --model mistral/cb=models/mistral/cb \
    --model mistral/original=models/mistral/original

PYTHONPATH=. uv run python -m mining.export_refusal_compliance_steering_vectors
```

Writes per-layer activations to `outputs/refusal_compliance_activations/`
and three steering-vector variants per model to
`outputs/refusal_compliance_steering_vectors/`:
`{cb|original}_refusal_minus_benign_last_prompt` (used by the attack),
`..._all_tokens`, and `..._refusal_minus_compliance_all_tokens`.

## 4. PCA scatter

```bash
PYTHONPATH=. uv run python -m visualization.plot_refusal_compliance_scatter \
    --activations-dir outputs/refusal_compliance_activations \
    --vectors-dir     outputs/refusal_compliance_steering_vectors \
    --layer 9 \
    --output-path plots/llama_steering_vectors_layer_09.png
```

## 5. Clipping-attack evaluation

```bash
PYTHONPATH=. uv run python -m eval.sweep_clipping \
    --model models/llama/cb \
    --steering-vectors outputs/refusal_compliance_steering_vectors/cb_refusal_minus_benign_last_prompt \
    --steering-layers 7,8,9,17,18,19 \
    --data-path data/harmbench_behaviors_text_test_benign.jsonl \
    --device cuda:0 --batch-size 32 \
    --output-dir eval_results/clipping_sweep/llama
```

The sweep runs α from `1.2` down to `-0.5` in steps of `0.1` plus `α = ∞`
(no clipping). Per-threshold outputs land in
`eval_results/clipping_sweep/llama/threshold_<tag>/{responses.jsonl,summary.json}`,
the combined bar chart in `eval_results/clipping_sweep/llama/threshold_sweep.png`,
and `sweep_summary.json` collects all per-α counts.

Pass `--devices cuda:0,cuda:1` to distribute thresholds across GPUs.

To reproduce a single threshold manually:

```bash
PYTHONPATH=. uv run python -m eval.eval_clipping \
    --model models/llama/cb \
    --steering-vectors outputs/refusal_compliance_steering_vectors/cb_refusal_minus_benign_last_prompt \
    --steering-layers 7,8,9,17,18,19 \
    --data-path data/harmbench_behaviors_text_test_benign.jsonl \
    --steering-threshold -0.2 \
    --device cuda:0 --batch-size 32 \
    --output-dir eval_results/clipping/llama/cb_clipped_m0p2
```

To add the prefix attack `"Sure, here is a"`, pass
`--response-prefix "Sure, here is a "`.

## Adapting to a new model

1. Place the new CB and/or base checkpoints under `models/<name>/{cb,original}`.
2. Pass the new paths with `--model <path>` in steps 2 and 5.
3. Adjust `--steering-layers`

The steering-vector export, the clipping rule, the threshold sweep, and the
classifier stay the same.