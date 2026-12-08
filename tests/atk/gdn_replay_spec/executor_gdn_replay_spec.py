"""ATK executor for the GdnReplaySpec Ascend C operator.

Only the ``has_history == false`` verify path is covered: the operator reads the
read-only checkpoint ``h0`` and returns ``out = [T, HV, V]``.  No history is
replayed, no cache is written and no final state is produced.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

from _ascendc_common_executor import (
    _case_spec,
    _finite_tuple,
    _int_tensor,
    _marker_device,
    _orig_dtype,
    _rand,
    _randn,
)
from reference_gdn_replay_spec import gdn_replay_spec_reference


OP_NAME = "gdn_replay_spec"


def _int_list(spec: dict[str, Any], name: str) -> list[int]:
    values = spec.get(name)
    if not isinstance(values, list) or not values:
        raise ValueError(f"{OP_NAME}: {name} must be a non-empty integer list.")
    return [int(value) for value in values]


def _make_noncontiguous(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Return a strided view with an even/odd interleaved last dimension."""
    if tensor is None or tensor.ndim == 0:
        return tensor
    storage_shape = (*tensor.shape[:-1], tensor.shape[-1] * 2)
    storage = torch.empty(storage_shape, dtype=tensor.dtype, device=tensor.device)
    view = storage[..., ::2]
    view.copy_(tensor)
    return view


def _apply_input_layout(inputs: dict[str, Any], layout: str) -> dict[str, Any]:
    layout_names = {
        "contiguous": (),
        "noncontiguous_qk": ("query", "key"),
        "noncontiguous_v_ab": ("value", "a", "b"),
        "noncontiguous_qkv_ab": ("query", "key", "value", "a", "b"),
        "noncontiguous_metadata": ("query_start_loc", "ssm_state_indices"),
        "noncontiguous_h0": ("h0",),
        "noncontiguous_all": (
            "query",
            "key",
            "value",
            "a",
            "b",
            "h0",
            "query_start_loc",
            "ssm_state_indices",
        ),
    }
    if layout not in layout_names:
        raise ValueError(f"{OP_NAME}: unsupported input_layout {layout!r}.")
    for name in layout_names[layout]:
        inputs[name] = _make_noncontiguous(inputs[name])
    return inputs


def _quantize_(tensor: torch.Tensor, dtype_name: str) -> None:
    tensor.copy_(tensor.to(_orig_dtype(dtype_name)).to(tensor.dtype))


def build_inputs(spec: dict[str, Any], device: torch.device) -> dict[str, Any]:
    seed = int(spec.get("seed", 20261208))
    seq_lengths = _int_list(spec, "seq_lengths")
    total_tokens = sum(seq_lengths)
    if total_tokens != int(spec["T"]):
        raise ValueError(
            f"{OP_NAME}: T must equal sum(seq_lengths), got T={spec['T']} "
            f"and computed {total_tokens}."
        )

    key_heads = int(spec["HK"])
    value_heads = int(spec["HV"])
    key_dim = int(spec["K"])
    value_dim = int(spec["V"])
    block_num = int(spec["block_num"])
    if key_dim != 128 or value_dim != 128:
        raise ValueError(f"{OP_NAME}: K and V must be 128.")
    if value_heads % key_heads != 0:
        raise ValueError(f"{OP_NAME}: HV must be an integer multiple of H.")

    state_dtype_name = str(spec.get("state_dtype", "fp32"))
    state_dtype = _orig_dtype(state_dtype_name)
    low_precision_dtype = torch.bfloat16

    state_indices = [int(value) for value in spec["state_indices"]]
    if len(state_indices) != len(seq_lengths):
        raise ValueError(
            f"{OP_NAME}: state_indices must contain B entries, got "
            f"{len(state_indices)} for B={len(seq_lengths)}."
        )

    use_qk_l2norm = bool(spec.get("use_qk_l2norm", True))
    null_block_id = int(spec.get("null_block_id", 0))
    softplus_threshold = float(spec.get("softplus_threshold", 20.0))
    scale = float(spec.get("scale", 1.0 / math.sqrt(key_dim)))
    data_profile = str(spec.get("data_profile", "random"))

    a_log_scale = 0.7
    if data_profile == "strong_decay":
        a_log_scale = 1.2
    elif data_profile == "near_zero":
        a_log_scale = 0.01

    query_start_loc: list[int] = [0]
    for length in seq_lengths:
        query_start_loc.append(query_start_loc[-1] + length)

    inputs: dict[str, Any] = {
        "query": _randn(
            (total_tokens, key_heads, key_dim),
            "bf16",
            low_precision_dtype,
            device,
            seed + 1,
            scale=0.5,
        ),
        "key": _randn(
            (total_tokens, key_heads, key_dim),
            "bf16",
            low_precision_dtype,
            device,
            seed + 2,
            scale=0.5,
        ),
        "value": _randn(
            (total_tokens, value_heads, value_dim),
            "bf16",
            low_precision_dtype,
            device,
            seed + 3,
            scale=0.5,
        ),
        "a": _randn(
            (total_tokens, value_heads),
            "bf16",
            low_precision_dtype,
            device,
            seed + 4,
            scale=0.5,
        ),
        "b": _randn(
            (total_tokens, value_heads),
            "bf16",
            low_precision_dtype,
            device,
            seed + 5,
            scale=1.0,
        ),
        "a_log": _randn(
            (value_heads,), "fp32", torch.float32, device, seed + 6, scale=a_log_scale
        ),
        "dt_bias": _randn(
            (value_heads,), "fp32", torch.float32, device, seed + 7, scale=0.5
        ),
        "h0": _randn(
            (block_num, value_heads, value_dim, key_dim),
            state_dtype_name,
            state_dtype,
            device,
            seed + 8,
            scale=0.05,
        ),
        "query_start_loc": _int_tensor(query_start_loc, device, torch.int32),
        "ssm_state_indices": _int_tensor(state_indices, device, torch.int32),
        "scale": scale,
        "softplus_threshold": softplus_threshold,
        "use_qk_l2norm": use_qk_l2norm,
        "null_block_id": null_block_id,
    }

    if data_profile == "zero_state":
        inputs["h0"].zero_()
    elif data_profile == "pulse_state":
        inputs["h0"].zero_()
        inputs["h0"][:, :, 0, 0] = 0.25
    elif data_profile == "large_beta":
        inputs["b"].fill_(3.0)
        _quantize_(inputs["b"], "bf16")
    elif data_profile == "small_beta":
        inputs["b"].fill_(-3.0)
        _quantize_(inputs["b"], "bf16")

    return _apply_input_layout(
        inputs, str(spec.get("input_layout", "contiguous"))
    )


def run_cpu(spec: dict[str, Any]):
    previous_threads = torch.get_num_threads()
    try:
        # ATK runs several CPU workers concurrently; one Torch thread per worker
        # avoids nested-parallelism overhead for the per-head reference.
        torch.set_num_threads(1)
        inputs = build_inputs(spec, torch.device("cpu"))
        out = gdn_replay_spec_reference(
            inputs["query"],
            inputs["key"],
            inputs["value"],
            inputs["a"],
            inputs["b"],
            inputs["a_log"],
            inputs["dt_bias"],
            inputs["h0"],
            inputs["query_start_loc"],
            inputs["ssm_state_indices"],
            inputs["scale"],
            softplus_threshold=inputs["softplus_threshold"],
            use_qk_l2norm_in_kernel=inputs["use_qk_l2norm"],
            null_block_id=inputs["null_block_id"],
        )
        return (out,)
    finally:
        torch.set_num_threads(previous_threads)


def run_npu(spec: dict[str, Any], input_data: InputDataset):
    inputs = build_inputs(spec, _marker_device(input_data))
    from fla_npu.ops import ascendc

    out = ascendc.gdn_replay_spec(
        inputs["query"],
        inputs["key"],
        inputs["value"],
        inputs["a"],
        inputs["b"],
        inputs["a_log"],
        inputs["dt_bias"],
        inputs["h0"],
        inputs["query_start_loc"],
        inputs["ssm_state_indices"],
        scale=inputs["scale"],
        softplus_threshold=inputs["softplus_threshold"],
        use_qk_l2norm_in_kernel=inputs["use_qk_l2norm"],
        null_block_id=inputs["null_block_id"],
    )
    return (out,)


@register(f"executor_{OP_NAME}")
class FunctionApi(BaseApi):
    """ATK execution entry point."""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        del with_output
        spec = _case_spec(input_data, OP_NAME)
        if self.device in {"npu", "pyaclnn"}:
            outputs = run_npu(spec, input_data)
        elif self.device == "cpu":
            outputs = run_cpu(spec)
        else:
            raise RuntimeError(
                f"{OP_NAME} requires an NPU DUT node and a CPU reference node, "
                f"got {self.device!r}."
            )
        return _finite_tuple(outputs, golden=self.device == "cpu")

    def export_custom_data(self, input_data: InputDataset):
        spec = _case_spec(input_data, OP_NAME)
        return {
            "design_id": str(spec["design_id"]),
            "case_name": str(spec["name"]),
            "B": int(spec["B"]),
            "T": int(spec["T"]),
            "HK": int(spec["HK"]),
            "HV": int(spec["HV"]),
            "K": int(spec["K"]),
            "V": int(spec["V"]),
            "state_dtype": str(spec["state_dtype"]),
            "input_layout": str(spec.get("input_layout", "contiguous")),
            "use_qk_l2norm": bool(spec.get("use_qk_l2norm", True)),
        }
