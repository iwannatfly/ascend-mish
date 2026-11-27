"""Mish candidate using equivalent rational forms of tanh(softplus(x))."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mish_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # e is in [0, 1]. Both branches avoid subtracting nearly equal values.
    e = tl.exp(-tl.abs(x))
    u = e * (e + 2.0)
    negative = u / (u + 2.0)
    positive = (1.0 + 2.0 * e) / (1.0 + 2.0 * e + 2.0 * e * e)
    result = x * tl.where(x > 0.0, positive, negative)
    tl.store(output_ptr + offsets, result, mask=mask)


def mish(x: torch.Tensor) -> torch.Tensor:
    """Evaluate Mish on an NPU tensor with the official input/output interface."""
    if not x.is_contiguous():
        x = x.contiguous()
    output = torch.empty_like(x)
    if x.numel():
        _mish_kernel[(triton.cdiv(x.numel(), 4096),)](
            x, output, x.numel(), BLOCK_SIZE=4096
        )
    return output
