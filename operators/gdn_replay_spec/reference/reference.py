#!/usr/bin/env python3
"""CPU golden for GdnReplaySpec (has_history == false).

The reference implements the chunked delta-rule formula from the user-provided
Triton kernel ``gdn_replayssm_spec_circular_kernel`` for the path where no
committed history is replayed.  Internally it computes in float64 and only
casts the returned output to the public operator dtype.

Public entry points:

    run_reference(...)            -> torch.Tensor [T, HV, V]
    run_reference_recurrence(...) -> torch.Tensor [T, HV, V]  (cross-check)

Only CPU/PyTorch and the Python standard library are required.
"""

from __future__ import annotations

import torch

_EPS = 1.0e-6


def _softplus(x: torch.Tensor, threshold: float) -> torch.Tensor:
    return torch.where(x <= threshold, torch.log1p(torch.exp(x)), x)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + _EPS)


def _check_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h0: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
) -> None:
    if q.dim() != 3 or k.dim() != 3:
        raise ValueError("q/k must be rank-3 [T, H, K]")
    if v.dim() != 3:
        raise ValueError("v must be rank-3 [T, HV, V]")
    if q.shape != k.shape:
        raise ValueError("q/k shapes must match")
    if q.shape[2] != 128 or v.shape[2] != 128:
        raise ValueError("only K=V=128 is supported")
    if v.shape[0] != q.shape[0]:
        raise ValueError("q/k/v must share the token dimension")
    hv = v.shape[1]
    if q.shape[1] <= 0 or hv <= 0 or hv % q.shape[1] != 0:
        raise ValueError("HV must be a positive multiple of H")
    if tuple(a.shape) != (q.shape[0], hv) or tuple(b.shape) != (q.shape[0], hv):
        raise ValueError("a/b must be [T, HV]")
    if tuple(a_log.shape) != (hv,) or tuple(dt_bias.shape) != (hv,):
        raise ValueError("a_log/dt_bias must be [HV]")
    if h0.dim() != 4 or tuple(h0.shape[1:]) != (hv, v.shape[2], q.shape[2]):
        raise ValueError("h0 must be [N, HV, V, K]")
    if query_start_loc.dim() != 1 or query_start_loc.numel() < 1:
        raise ValueError("query_start_loc must be [B+1]")
    batch = query_start_loc.numel() - 1
    if tuple(ssm_state_indices.shape) != (batch,):
        raise ValueError("ssm_state_indices must be [B]")
    offsets = query_start_loc.to(torch.int64)
    if offsets[0].item() < 0 or offsets[-1].item() > q.shape[0]:
        raise ValueError("query_start_loc out of range")
    if torch.any(offsets[1:] < offsets[:-1]):
        raise ValueError("query_start_loc must be non-decreasing")
    if ssm_state_indices.numel() > 0:
        if ssm_state_indices.min().item() < 0 or ssm_state_indices.max().item() >= h0.shape[0]:
            raise ValueError("ssm_state_indices out of range")


def run_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h0: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    scale: float,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Chunked delta-rule golden (float64 internal)."""

    _check_inputs(q, k, v, a, b, a_log, dt_bias, h0, query_start_loc, ssm_state_indices)
    offsets = query_start_loc.to(torch.int64).cpu()
    indices = ssm_state_indices.to(torch.int64).cpu()
    public_dtype = q.dtype if output_dtype is None else output_dtype

    total_tokens, key_heads, key_dim = q.shape
    value_heads, value_dim = v.shape[1], v.shape[2]
    head_ratio = value_heads // key_heads

    q64 = q.detach().to(torch.float64)
    k64 = k.detach().to(torch.float64)
    v64 = v.detach().to(torch.float64)
    a64 = a.detach().to(torch.float64)
    b64 = b.detach().to(torch.float64)
    alog64 = a_log.detach().to(torch.float64)
    dt64 = dt_bias.detach().to(torch.float64)
    h064 = h0.detach().to(torch.float64)

    out = torch.zeros((total_tokens, value_heads, value_dim), dtype=torch.float64)

    for request in range(offsets.numel() - 1):
        bos = int(offsets[request].item())
        eos = int(offsets[request + 1].item())
        seq_len = eos - bos
        if seq_len <= 0:
            continue
        state_idx = int(indices[request].item())
        if state_idx <= int(null_block_id):
            continue
        if seq_len > 8:
            raise ValueError("only spec windows up to 8 tokens are supported")
        for hv in range(value_heads):
            hk = hv // head_ratio
            gate = -torch.exp(alog64[hv]) * _softplus(
                a64[bos:eos, hv] + dt64[hv], softplus_threshold
            )
            gate_cumsum = torch.cumsum(gate, dim=0)
            exp_gate = torch.exp(gate_cumsum)
            beta = torch.sigmoid(b64[bos:eos, hv])

            q_tile = q64[bos:eos, hk]
            k_tile = k64[bos:eos, hk]
            if use_qk_l2norm_in_kernel:
                q_tile = _normalize(q_tile)
                k_tile = _normalize(k_tile)
            q_tile = q_tile * float(scale)

            state = h064[state_idx, hv]
            kk = k_tile @ k_tile.transpose(0, 1)
            kq = k_tile @ q_tile.transpose(0, 1)
            hw_q = state @ q_tile.transpose(0, 1)  # [V, S]
            hw_k = state @ k_tile.transpose(0, 1)  # [V, S]

            lower = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=-1)
            a_mat = torch.where(
                lower,
                beta[:, None]
                * torch.exp(gate_cumsum[:, None] - gate_cumsum[None, :])
                * kk,
                torch.zeros_like(kk),
            )
            eye = torch.eye(seq_len, dtype=torch.float64)
            t_mat = torch.linalg.solve_triangular(eye + a_mat, eye, upper=False)

            r_mat = beta[None, :] * (
                v64[bos:eos, hv].transpose(0, 1) - exp_gate[None, :] * hw_k
            )  # [V, S]
            d_spec = r_mat @ t_mat.transpose(0, 1)  # [V, S]

            upper = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=0)
            f_mat = torch.where(
                upper,
                torch.exp(gate_cumsum[None, :] - gate_cumsum[:, None]) * kq,
                torch.zeros_like(kq),
            )
            o_tile = exp_gate[None, :] * hw_q + d_spec @ f_mat  # [V, S]
            out[bos:eos, hv] = o_tile.transpose(0, 1)

    return out.to(public_dtype)


def run_reference_recurrence(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h0: torch.Tensor,
    query_start_loc: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    scale: float,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Recurrent cross-check of the same no-history semantics."""

    _check_inputs(q, k, v, a, b, a_log, dt_bias, h0, query_start_loc, ssm_state_indices)
    offsets = query_start_loc.to(torch.int64).cpu()
    indices = ssm_state_indices.to(torch.int64).cpu()
    public_dtype = q.dtype if output_dtype is None else output_dtype

    total_tokens, key_heads, _ = q.shape
    value_heads, value_dim = v.shape[1], v.shape[2]
    head_ratio = value_heads // key_heads

    q64 = q.detach().to(torch.float64)
    k64 = k.detach().to(torch.float64)
    v64 = v.detach().to(torch.float64)
    a64 = a.detach().to(torch.float64)
    b64 = b.detach().to(torch.float64)
    alog64 = a_log.detach().to(torch.float64)
    dt64 = dt_bias.detach().to(torch.float64)
    h064 = h0.detach().to(torch.float64)
    out = torch.zeros((total_tokens, value_heads, value_dim), dtype=torch.float64)

    for request in range(offsets.numel() - 1):
        bos = int(offsets[request].item())
        eos = int(offsets[request + 1].item())
        if eos <= bos:
            continue
        state_idx = int(indices[request].item())
        if state_idx <= int(null_block_id):
            continue
        if eos - bos > 8:
            raise ValueError("only spec windows up to 8 tokens are supported")
        for hv in range(value_heads):
            hk = hv // head_ratio
            state = h064[state_idx, hv].clone()
            for token in range(bos, eos):
                gate = -torch.exp(alog64[hv]) * _softplus(
                    a64[token, hv] + dt64[hv], softplus_threshold
                )
                beta = torch.sigmoid(b64[token, hv])
                q_tile = q64[token, hk]
                k_tile = k64[token, hk]
                if use_qk_l2norm_in_kernel:
                    q_tile = _normalize(q_tile)
                    k_tile = _normalize(k_tile)
                q_tile = q_tile * float(scale)
                decay = torch.exp(gate)
                state = state * decay
                delta = beta * (v64[token, hv] - state @ k_tile)
                state = state + torch.outer(delta, k_tile)
                out[token, hv] = state @ q_tile

    return out.to(public_dtype)


__all__ = ["run_reference", "run_reference_recurrence"]
