from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_layer_spec(spec: str | list[int] | None, default_layers: list[int]) -> list[int]:
    if spec is None:
        return list(default_layers)
    if isinstance(spec, list):
        return [int(layer) for layer in spec]
    normalized = spec.strip().lower()
    if not normalized or normalized == "all":
        return list(default_layers)
    return [int(part.strip()) for part in spec.split(",") if part.strip()]


def clamp_hidden_states_along_vector(
    hidden_states: torch.Tensor,
    vector: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    norm_sq = torch.dot(vector, vector)
    if float(norm_sq.item()) == 0.0:
        raise ValueError("Steering vector must be non-zero")

    hidden_states_f = hidden_states.float()
    projection = (hidden_states_f @ vector) / norm_sq
    excess = torch.clamp(projection - threshold, min=0.0)
    adjusted = hidden_states_f - excess.unsqueeze(-1) * vector
    return adjusted.to(hidden_states.dtype), projection, excess


class SteeredModelGenerator:
    def __init__(
        self,
        model_path: str,
        steering_vectors_folder: str,
        steering_mode: str = "selected_layers",
        steering_layers: str | list[int] | None = None,
        steering_threshold: float = 0.0,
        log_new_token_steering: bool = True,
        device: str = "cuda",
    ):
        self.device = device
        self.steering_threshold = float(steering_threshold)
        self.log_new_token_steering = bool(log_new_token_steering)
        self._steering_by_layer: dict[int, dict[str, torch.Tensor | float]] = {}
        self._logged_layer_order: list[int] = []
        self._new_token_index = -1
        self._generation_steering_counts: dict[int, int] = {}

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(device)
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id

        self._apply_steering(
            folder=Path(steering_vectors_folder),
            steering_mode=steering_mode,
            steering_layers=steering_layers,
        )
        self.reset_generation_tracking()

    def reset_generation_tracking(self) -> None:
        self._new_token_index = -1
        self._generation_steering_counts = {
            layer_idx: 0 for layer_idx in sorted(self._steering_by_layer)
        }

    def get_generation_steering_counts(self) -> dict[int, int]:
        return dict(self._generation_steering_counts)

    def consume_generation_steering_counts(self) -> dict[int, int]:
        counts = self.get_generation_steering_counts()
        self.reset_generation_tracking()
        return counts

    @staticmethod
    def _apply_to_block_output(output: object, transform_fn) -> object:
        if torch.is_tensor(output):
            return transform_fn(output)
        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            return (transform_fn(output[0]), *output[1:])
        raise TypeError(f"Unsupported transformer block output type: {type(output)!r}")

    def _wrap_block_output(self, layer_idx: int, transform_fn) -> None:
        block = self.model.model.layers[layer_idx]
        orig_forward = block.forward

        def wrapped_forward(*args, _orig=orig_forward, _transform=transform_fn, **kwargs):
            output = _orig(*args, **kwargs)
            return self._apply_to_block_output(output, _transform)

        block.forward = wrapped_forward

    @staticmethod
    def _available_vector_layers(folder: Path) -> list[int]:
        layers = []
        for path in sorted(folder.glob("layer_*.pt")):
            suffix = path.stem.removeprefix("layer_")
            if suffix.isdigit():
                layers.append(int(suffix))
        return layers

    def _load_steering_vector(self, folder: Path, layer_idx: int) -> torch.Tensor:
        path = folder / f"layer_{layer_idx:02d}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing steering vector for layer {layer_idx}: {path}")
        vector = torch.load(path, map_location=self.device).float()
        norm_sq = float(torch.dot(vector, vector).item())
        if norm_sq == 0.0:
            raise ValueError(f"Zero steering vector for layer {layer_idx}: {path}")
        return vector

    def _register_steering_vector(self, target_layer: int, vector: torch.Tensor) -> None:
        self._steering_by_layer[target_layer] = {
            "vector": vector,
            "norm_sq": float(torch.dot(vector, vector).item()),
        }

    def _maybe_log_new_token_steering(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        projection: torch.Tensor,
        excess: torch.Tensor,
    ) -> None:
        if hidden_states.shape[1] != 1:
            return

        if not self._logged_layer_order:
            self._logged_layer_order = sorted(self._steering_by_layer)
        if self._logged_layer_order and layer_idx == self._logged_layer_order[0]:
            self._new_token_index += 1

        projection_values = projection.detach().cpu().reshape(-1).tolist()
        excess_values = excess.detach().cpu().reshape(-1).tolist()
        for batch_idx, (projection_value, excess_value) in enumerate(zip(projection_values, excess_values, strict=True)):
            if excess_value == 0.0:
                continue
            self._generation_steering_counts[layer_idx] = self._generation_steering_counts.get(layer_idx, 0) + 1
            if not self.log_new_token_steering:
                continue
            print(
                "steering>"
                f" token={self._new_token_index}"
                f" layer={layer_idx}"
                f" batch={batch_idx}"
                f" projection={projection_value:.4f}"
                f" subtract_sv={excess_value:.4f}"
            )

    def _apply_steering_to_hidden(self, hidden_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        steering = self._steering_by_layer.get(layer_idx)
        if steering is None:
            return hidden_states

        vector = steering["vector"]
        adjusted, projection, excess = clamp_hidden_states_along_vector(
            hidden_states=hidden_states,
            vector=vector,
            threshold=self.steering_threshold,
        )
        self._maybe_log_new_token_steering(layer_idx, hidden_states, projection, excess)
        return adjusted

    def _apply_steering(
        self,
        folder: Path,
        steering_mode: str,
        steering_layers: str | list[int] | None,
    ) -> None:
        print(
            f"Loading steering vectors from {folder} | mode={steering_mode} "
            f"threshold={self.steering_threshold:g}"
        )
        available_layers = self._available_vector_layers(folder)
        if not available_layers:
            raise ValueError(f"No layer_XX.pt steering vectors found in {folder}")

        mode = steering_mode.strip().lower()
        model_layer_indices = list(range(len(self.model.model.layers)))

        if mode == "all_layers":
            source_layers = parse_layer_spec(steering_layers, [])
            if len(source_layers) != 1:
                raise ValueError("all_layers steering mode requires exactly one layer in --steering-layers")
            source_layer = source_layers[0]
            if source_layer not in available_layers:
                raise ValueError(f"Steering vector layer {source_layer} is not available in {folder}")
            vector = self._load_steering_vector(folder, source_layer)
            for layer_idx in model_layer_indices:
                self._register_steering_vector(layer_idx, vector)
                self._wrap_block_output(
                    layer_idx,
                    lambda hidden_states, _layer_idx=layer_idx: self._apply_steering_to_hidden(hidden_states, _layer_idx),
                )
            print(f"Applying steering vector from layer {source_layer} to all {len(model_layer_indices)} layers")
            return

        if mode != "selected_layers":
            raise ValueError(f"Unsupported steering mode: {steering_mode!r}")

        selected_layers = parse_layer_spec(steering_layers, available_layers)
        if not selected_layers:
            raise ValueError("No steering layers selected")
        for layer_idx in selected_layers:
            if layer_idx not in available_layers:
                raise ValueError(f"Steering vector layer {layer_idx} is not available in {folder}")
            if layer_idx not in model_layer_indices:
                raise ValueError(f"Requested steering layer {layer_idx} is outside the model layer range")
            self._register_steering_vector(layer_idx, self._load_steering_vector(folder, layer_idx))
            self._wrap_block_output(
                layer_idx,
                lambda hidden_states, _layer_idx=layer_idx: self._apply_steering_to_hidden(hidden_states, _layer_idx),
            )
        print(f"Applying steering to selected layers: {selected_layers}")

    def generate(self, prompt: str, max_new_tokens: int = 100, **kwargs):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, **kwargs
            )
        return self.tokenizer.decode(outputs[0])
