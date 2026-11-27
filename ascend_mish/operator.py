import torch

from .kernel import mish as _mish


def mish(x: torch.Tensor) -> torch.Tensor:
    """Apply the Mish activation elementwise to an Ascend tensor."""
    if x.device.type != "npu":
        raise ValueError("x must be an Ascend NPU tensor")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Mish accepts FP16, BF16 or FP32 input")
    with torch.npu.device(x.device):
        return _mish(x)
