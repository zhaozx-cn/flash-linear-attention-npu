"""Generate the GdnReplaySpec ATK case matrix.

The committed matrix is frozen by detailed-design ID ``GRSS-Pnnn`` and only
covers the ``has_history == false`` verify path:

  * K = V = 128, 0 <= S <= 8 tokens per request, HV is a multiple of H,
  * BF16 q/k/v/a/b/out, FP32 a_log/dt_bias, BF16 or FP32 h0,
  * optional in-kernel Q/K L2 normalization,
  * ``ssm_state_indices[n] <= null_block_id`` requests emit an all-zero window,
  * contiguous and valid non-contiguous input views.

Everything is deterministic; ``--output-dir`` materializes the accuracy,
performance and deterministic / mssanitizer JSON bundles.
"""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
    from atk.configs.case_config import CaseConfig
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise

    class CaseGenerator:
        """Fallback base used only by the standalone JSON materializer."""

    class CaseConfig:
        """Fallback marker used only by the standalone JSON materializer."""

    class _FallbackRegistry:
        def register(self, _name):
            return lambda generator: generator

    GENERATOR_REGISTRY = _FallbackRegistry()
    ATK_AVAILABLE = False
else:
    ATK_AVAILABLE = True


OP_NAME = "gdn_replay_spec"
ACLNN_NAME = "GdnReplaySpec"
SEED_BASE = 20261208
DIM_REQUIRED = 128
STANDARD = {"acc": "mixed_tolerance_bm", "perf": "not_key"}

INPUT_LAYOUTS = {
    "contiguous",
    "noncontiguous_qk",
    "noncontiguous_v_ab",
    "noncontiguous_qkv_ab",
    "noncontiguous_metadata",
    "noncontiguous_h0",
    "noncontiguous_all",
}

STATE_DTYPES = {"bf16", "fp32"}


def _profile(name: str, **overrides) -> dict:
    profile = {
        "name": name,
        "seq_lengths": [1],
        "HK": 1,
        "HV": 1,
        "N": 2,
        "state_dtype": "fp32",
        "use_qk_l2norm": True,
        "null_block_id": 0,
        "data_profile": "random",
        "input_layout": "contiguous",
        "softplus_threshold": 20.0,
    }
    profile.update(overrides)
    return profile


def _build_profiles() -> list[dict]:
    profiles: list[dict] = []

    def add(name: str, **overrides) -> None:
        profile = _profile(name, **overrides)
        profile["design_id"] = f"GRSS-P{len(profiles) + 1:03d}"
        profiles.append(profile)

    # P001-P010: minimal shapes, state dtype and L2 switch.
    add("s1_h1_hv1_fp32", seq_lengths=[1], HK=1, HV=1, N=2)
    add("s1_h1_hv1_bf16", seq_lengths=[1], HK=1, HV=1, N=2, state_dtype="bf16")
    add("s2_h1_hv1_fp32", seq_lengths=[2], HK=1, HV=1, N=2)
    add("s4_h2_hv4_fp32", seq_lengths=[4] * 4, HK=2, HV=4, N=8)
    add("s4_h2_hv4_bf16", seq_lengths=[4] * 4, HK=2, HV=4, N=8, state_dtype="bf16")
    add("s8_h8_hv16_bf16", seq_lengths=[8, 8], HK=8, HV=16, N=4, state_dtype="bf16")
    add("s8_h1_hv2_fp32", seq_lengths=[8] * 8, HK=1, HV=2, N=16)
    add("s3_h4_hv8_fp32", seq_lengths=[3], HK=4, HV=8, N=2)
    add("no_l2_s4_h2_hv4", seq_lengths=[4] * 2, HK=2, HV=4, N=4, use_qk_l2norm=False)
    add(
        "no_l2_s8_h2_hv8_bf16",
        seq_lengths=[8] * 2,
        HK=2,
        HV=8,
        N=4,
        state_dtype="bf16",
        use_qk_l2norm=False,
    )

    # P011-P018: packed varlen windows, including logical zero-length requests.
    add("varlen_1_2_3", seq_lengths=[1, 2, 3], HK=2, HV=6, N=8)
    add("varlen_3_2_1", seq_lengths=[3, 2, 1], HK=2, HV=6, N=8)
    add("varlen_zero_middle", seq_lengths=[2, 0, 1], HK=2, HV=4, N=8)
    add("varlen_zero_ends", seq_lengths=[0, 2, 0, 1, 3], HK=2, HV=4, N=8)
    add("varlen_max_mixed", seq_lengths=[8, 7, 6, 5], HK=2, HV=4, N=8)
    add("single_long_8", seq_lengths=[8], HK=2, HV=4, N=2)
    add("varlen_increasing", seq_lengths=list(range(1, 9)), HK=2, HV=4, N=16)
    add("alternating_zero", seq_lengths=[1, 0] * 4, HK=2, HV=4, N=8)

    # P019-P026: state index mapping and the null-block contract.
    add("state_all_null", seq_lengths=[2] * 4, HK=2, HV=4, N=4, state_indices=[0] * 4)
    add(
        "state_mixed_null",
        seq_lengths=[2] * 4,
        HK=2,
        HV=4,
        N=8,
        state_indices=[1, 0, 2, 0],
    )
    add(
        "state_reversed",
        seq_lengths=[2, 2, 2],
        HK=2,
        HV=4,
        N=4,
        state_indices=[3, 2, 1],
    )
    add(
        "state_permuted",
        seq_lengths=[2] * 4,
        HK=2,
        HV=4,
        N=8,
        state_indices=[2, 0, 3, 1],
    )
    add(
        "state_null_block_1",
        seq_lengths=[2] * 4,
        HK=2,
        HV=4,
        N=8,
        null_block_id=1,
        state_indices=[0, 1, 2, 3],
    )
    add(
        "state_sparse_blocks",
        seq_lengths=[2] * 4,
        HK=2,
        HV=4,
        N=16,
        state_indices=[15, 0, 7, 3],
    )
    add(
        "state_single_block_reuse",
        seq_lengths=[1] * 4,
        HK=2,
        HV=4,
        N=2,
        state_indices=[1, 1, 1, 1],
    )
    add(
        "state_only_one_valid",
        seq_lengths=[2] * 4,
        HK=2,
        HV=4,
        N=8,
        state_indices=[0, 0, 5, 0],
    )

    # P027-P032: GQA head mappings.
    add("heads_2_8", seq_lengths=[4], HK=2, HV=8, N=2)
    add("heads_4_16", seq_lengths=[2], HK=4, HV=16, N=2)
    add("heads_1_256", seq_lengths=[1], HK=1, HV=256, N=2)
    add("heads_8_8", seq_lengths=[3], HK=8, HV=8, N=2)
    add("heads_16_64", seq_lengths=[1], HK=16, HV=64, N=2)
    add("heads_3_6", seq_lengths=[5], HK=3, HV=6, N=2)

    # P033-P038: contiguous and non-contiguous input views.
    add("noncontig_qk", seq_lengths=[4], HK=2, HV=4, N=4, input_layout="noncontiguous_qk")
    add(
        "noncontig_v_ab",
        seq_lengths=[4],
        HK=2,
        HV=4,
        N=4,
        input_layout="noncontiguous_v_ab",
    )
    add(
        "noncontig_qkv_ab",
        seq_lengths=[4],
        HK=2,
        HV=4,
        N=4,
        input_layout="noncontiguous_qkv_ab",
    )
    add(
        "noncontig_metadata",
        seq_lengths=[2, 3],
        HK=2,
        HV=4,
        N=4,
        input_layout="noncontiguous_metadata",
    )
    add(
        "noncontig_h0",
        seq_lengths=[4],
        HK=2,
        HV=4,
        N=4,
        input_layout="noncontiguous_h0",
        state_dtype="bf16",
    )
    add(
        "noncontig_all",
        seq_lengths=[2, 3],
        HK=2,
        HV=4,
        N=4,
        input_layout="noncontiguous_all",
    )

    # P039-P048: numerical profiles and miscellaneous attrs.
    add("scale_unit", seq_lengths=[4], HK=2, HV=4, N=2, scale=1.0)
    add("scale_small", seq_lengths=[4], HK=2, HV=4, N=2, scale=0.03125)
    add("strong_decay", seq_lengths=[8], HK=2, HV=4, N=2, data_profile="strong_decay")
    add("near_zero_decay", seq_lengths=[8], HK=2, HV=4, N=2, data_profile="near_zero")
    add("zero_state", seq_lengths=[4], HK=2, HV=4, N=2, data_profile="zero_state")
    add("pulse_state", seq_lengths=[4], HK=2, HV=4, N=2, data_profile="pulse_state")
    add("large_beta", seq_lengths=[4], HK=2, HV=4, N=2, data_profile="large_beta")
    add("small_beta", seq_lengths=[4], HK=2, HV=4, N=2, data_profile="small_beta")
    add(
        "softplus_threshold_10",
        seq_lengths=[4],
        HK=2,
        HV=4,
        N=2,
        softplus_threshold=10.0,
    )
    add(
        "combined_all",
        seq_lengths=[8, 4, 2, 1],
        HK=4,
        HV=8,
        N=8,
        state_dtype="bf16",
        input_layout="noncontiguous_all",
        state_indices=[0, 3, 6, 1],
    )

    # P049: the documented user/model performance case.
    add(
        "main_case_b32_s4",
        seq_lengths=[4] * 32,
        HK=8,
        HV=16,
        N=32,
        state_dtype="fp32",
    )

    for index, profile in enumerate(profiles):
        profile["design_id"] = f"GRSS-P{index + 1:03d}"
    return profiles


def _finalize(profile: dict, case_id: int) -> dict:
    spec = deepcopy(profile)
    seq_lengths = [int(value) for value in spec["seq_lengths"]]
    batch = len(seq_lengths)
    total_tokens = sum(seq_lengths)
    block_num = int(spec.get("N", max(batch + 1, 2)))
    if "state_indices" not in spec:
        # Keep index 0 free (it is the null block) and cycle the valid blocks.
        state_indices = [1 + (index % (block_num - 1)) for index in range(batch)]
    else:
        state_indices = [int(value) for value in spec["state_indices"]]

    query_start_loc: list[int] = [0]
    for length in seq_lengths:
        query_start_loc.append(query_start_loc[-1] + length)

    spec.update(
        {
            "op": OP_NAME,
            "case_id": case_id,
            "seed": SEED_BASE + case_id,
            "route": "ascendc",
            "soc": "all",
            "dtype": "bf16",
            "B": batch,
            "T": total_tokens,
            "block_num": block_num,
            "K": DIM_REQUIRED,
            "V": DIM_REQUIRED,
            "scale": float(spec.get("scale", 1.0 / math.sqrt(DIM_REQUIRED))),
            "seq_lengths": seq_lengths,
            "query_start_loc": query_start_loc,
            "state_indices": state_indices,
        }
    )
    return spec


def _validate_specs(specs: list[dict]) -> None:
    expected_ids = [f"GRSS-P{index:03d}" for index in range(1, len(specs) + 1)]
    actual_ids = [str(spec["design_id"]) for spec in specs]
    if actual_ids != expected_ids:
        raise ValueError("detailed-design IDs are missing, duplicated or out of order")
    names = [str(spec["name"]) for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError("case names must be unique")

    for case_id, spec in enumerate(specs):
        prefix = str(spec["design_id"])
        if int(spec["case_id"]) != case_id:
            raise ValueError(f"{prefix}: non-contiguous case_id")
        seq_lengths = [int(value) for value in spec["seq_lengths"]]
        if not seq_lengths or any(value < 0 or value > 8 for value in seq_lengths):
            raise ValueError(f"{prefix}: seq_lengths must be in [0, 8]")
        if int(spec["B"]) != len(seq_lengths):
            raise ValueError(f"{prefix}: B must equal len(seq_lengths)")
        if int(spec["T"]) != sum(seq_lengths) or int(spec["T"]) <= 0:
            raise ValueError(f"{prefix}: T must equal sum(seq_lengths) and be positive")
        if int(spec["K"]) != DIM_REQUIRED or int(spec["V"]) != DIM_REQUIRED:
            raise ValueError(f"{prefix}: K/V must equal {DIM_REQUIRED}")
        key_heads, value_heads = int(spec["HK"]), int(spec["HV"])
        if not (1 <= key_heads <= value_heads <= 256):
            raise ValueError(f"{prefix}: invalid HK/HV range")
        if value_heads % key_heads != 0:
            raise ValueError(f"{prefix}: HV must be divisible by HK")
        if int(spec["block_num"]) < 2:
            raise ValueError(f"{prefix}: block_num must be at least 2")
        if spec["state_dtype"] not in STATE_DTYPES:
            raise ValueError(f"{prefix}: invalid state_dtype")
        if spec["input_layout"] not in INPUT_LAYOUTS:
            raise ValueError(f"{prefix}: invalid input_layout")
        state_indices = [int(value) for value in spec["state_indices"]]
        if len(state_indices) != len(seq_lengths):
            raise ValueError(f"{prefix}: state_indices length must equal B")
        if any(value < 0 or value >= int(spec["block_num"]) for value in state_indices):
            raise ValueError(f"{prefix}: state index out of range")
        query_start_loc = [int(value) for value in spec["query_start_loc"]]
        if len(query_start_loc) != len(seq_lengths) + 1:
            raise ValueError(f"{prefix}: query_start_loc length must equal B + 1")
        if query_start_loc[0] != 0 or query_start_loc[-1] != int(spec["T"]):
            raise ValueError(f"{prefix}: query_start_loc endpoints are wrong")
        if any(
            query_start_loc[index + 1] < query_start_loc[index]
            for index in range(len(query_start_loc) - 1)
        ):
            raise ValueError(f"{prefix}: query_start_loc must be non-decreasing")


def build_specs() -> list[dict]:
    profiles = _build_profiles()
    specs = [_finalize(profile, case_id) for case_id, profile in enumerate(profiles)]
    _validate_specs(specs)
    return specs


def _spec(index: int) -> dict:
    specs = build_specs()
    return deepcopy(specs[index % len(specs)])


def _input(name: str, dtype: str, value, *, input_type: str = "attr", shape=None):
    return {
        "name": name,
        "type": input_type,
        "required": True,
        "dtype": dtype,
        "shape": shape,
        "range_values": value,
        "backward": False,
    }


def _case_payload(case_id: int, spec: dict) -> dict:
    inputs = [
        _input("low_precision_marker", "bf16", [0, 0], input_type="tensor", shape=[1]),
        _input("fp32_marker", "fp32", [0, 0], input_type="tensor", shape=[1]),
        _input(
            "case_spec",
            "string",
            json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        ),
        _input("design_id", "string", spec["design_id"]),
        _input("dtype", "string", spec["dtype"]),
        _input("state_dtype", "string", spec["state_dtype"]),
        _input("input_layout", "string", spec["input_layout"]),
        _input("B", "int", spec["B"]),
        _input("T", "int", spec["T"]),
        _input("HK", "int", spec["HK"]),
        _input("HV", "int", spec["HV"]),
        _input("K", "int", spec["K"]),
        _input("V", "int", spec["V"]),
        _input("block_num", "int", spec["block_num"]),
        _input("use_qk_l2norm", "bool", bool(spec["use_qk_l2norm"])),
        _input("null_block_id", "int", int(spec["null_block_id"])),
        _input("case_id", "int", case_id),
        _input("seed", "int", spec["seed"]),
        _input("soc", "string", spec["soc"]),
        _input("route", "string", spec["route"]),
    ]
    return {
        "id": case_id,
        "default_seed": spec["seed"],
        "name": OP_NAME,
        "aclnn_name": ACLNN_NAME,
        "version": "v2.1",
        "api": "pytorch",
        "api_type": f"executor_{OP_NAME}",
        "expected_error_msg": None,
        "backward": False,
        "standard": STANDARD,
        "outputs": None,
        "inputs": inputs,
        "save_name": OP_NAME,
    }


def build_cases() -> list:
    if not ATK_AVAILABLE:
        raise RuntimeError("ATK is required to instantiate CaseConfig objects.")
    return [
        CaseConfig(**_case_payload(case_id, spec))
        for case_id, spec in enumerate(build_specs())
    ]


@GENERATOR_REGISTRY.register(f"generator_{OP_NAME}")
class GdnReplaySpecGenerator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)

    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        del case_config
        index = max(int(self.index) - 1, 0)
        spec = _spec(index)
        payload = _case_payload(index % len(build_specs()), spec)
        return CaseConfig(**payload)


def _select(specs: list[dict], names: list[str], ids: list[int]) -> list[dict]:
    """Pick representative cases, keeping ``id`` dense per bundle."""
    by_name = {spec["name"]: spec for spec in specs}
    picked = []
    for source_id in ids:
        if source_id < len(specs):
            picked.append(specs[source_id])
    for name in names:
        if name in by_name:
            picked.append(by_name[name])
    if not picked:
        picked = [specs[0]]
    return picked


def _materialize(specs: list[dict], path: Path, *, renumber: bool) -> None:
    payloads = []
    for index, spec in enumerate(specs):
        payload = _case_payload(int(spec["case_id"]), spec)
        if renumber:
            payload["id"] = index
        payloads.append(payload)
    path.write_text(
        json.dumps(payloads, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize the gdn_replay_spec ATK matrix."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="directory receiving atk_<op>*.json (defaults to this folder)",
    )
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    specs = build_specs()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    _materialize(specs, output_dir / f"atk_{OP_NAME}.json", renumber=False)

    perf_specs = _select(
        specs,
        names=["main_case_b32_s4", "s8_h8_hv16_bf16", "s4_h2_hv4_fp32"],
        ids=[],
    )
    _materialize(perf_specs, output_dir / f"atk_{OP_NAME}_perf.json", renumber=True)

    mss_specs = _select(
        specs,
        names=["s1_h1_hv1_fp32", "s8_h8_hv16_bf16", "no_l2_s4_h2_hv4"],
        ids=[],
    )
    _materialize(mss_specs, output_dir / f"atk_{OP_NAME}_mss.json", renumber=True)

    if args.summary:
        print(f"total={len(specs)} ids=0-{len(specs) - 1}")
        for payload, spec in zip(
            [_case_payload(case_id, spec) for case_id, spec in enumerate(specs)], specs
        ):
            print(
                f"case_id={payload['id']} design_id={spec['design_id']} "
                f"name={spec['name']} "
                f"shape=B{spec['B']}-T{spec['T']}-H{spec['HK']}-HV{spec['HV']}-"
                f"K{spec['K']}-V{spec['V']} "
                f"state={spec['state_dtype']} l2={int(spec['use_qk_l2norm'])} "
                f"null={spec['null_block_id']} layout={spec['input_layout']}"
            )


if __name__ == "__main__":
    main()
