"""Pure PyTorch reference for GdnReplaySpec (``has_history == false``).

The operator implements the verify-only path of the GDN ReplaySSM speculative
decode kernel: starting from the read-only checkpoint ``h0`` it runs the gated
delta-rule recurrence for every request window and emits the verify output
``out = [T, HV, V]``.  No history is replayed and no cache is written.

This file is self-contained so the ATK CPU golden node can import it directly.
Internally everything is computed in float64 and only the final tensor is cast
back to the public output dtype (BF16), matching the operator contract.
"""

from __future__ import annotations

import torch

_EPS = 1.0e-6


def _softplus(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Stable softplus with the Triton kernel's large-input cut-off."""
    return torch.where(x <= float(threshold), torch.log1p(torch.exp(x)), x)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    """L2 normalization with the kernel's ``+1e-6`` epsilon."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + _EPS)


def gdn_replay_spec_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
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
) -> torch.Tensor:
    """Recurrent gated delta-rule golden for the no-history verify path."""

    offsets = [int(value) for value in query_start_loc.detach().cpu().tolist()]
    indices = [int(value) for value in ssm_state_indices.detach().cpu().tolist()]

    total_tokens, key_heads, key_dim = query.shape
    value_heads, value_dim = value.shape[1], value.shape[2]
    head_group = value_heads // key_heads

    q64 = query.detach().to(torch.float64)
    k64 = key.detach().to(torch.float64)
    v64 = value.detach().to(torch.float64)
    a64 = a.detach().to(torch.float64)
    b64 = b.detach().to(torch.float64)
    alog64 = a_log.detach().to(torch.float64)
    dt64 = dt_bias.detach().to(torch.float64)
    h064 = h0.detach().to(torch.float64)

    out = torch.zeros(
        (total_tokens, value_heads, value_dim), dtype=torch.float64
    )

    for request in range(len(offsets) - 1):
        bos = offsets[request]
        eos = offsets[request + 1]
        if eos <= bos:
            continue
        slot = indices[request]
        if slot <= int(null_block_id):
            # Reserved / invalid block: the operator emits an all-zero window.
            continue

        for value_head in range(value_heads):
            key_head = value_head // head_group
            state = h064[slot, value_head].clone()
            gate_scale = torch.exp(alog64[value_head])
            bias = dt64[value_head]

            for token in range(bos, eos):
                gate = -gate_scale * _softplus(
                    a64[token, value_head] + bias, softplus_threshold
                )
                beta = torch.sigmoid(b64[token, value_head])

                q_vec = q64[token, key_head]
                k_vec = k64[token, key_head]
                if use_qk_l2norm_in_kernel:
                    q_vec = _normalize(q_vec)
                    k_vec = _normalize(k_vec)
                q_vec = q_vec * float(scale)

                state = state * torch.exp(gate)
                delta = beta * (v64[token, value_head] - state @ k_vec)
                state = state + torch.outer(delta, k_vec)
                out[token, value_head] = state @ q_vec

    return out.to(value.dtype)


__all__ = ["gdn_replay_spec_reference"]
