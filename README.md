# Mish

稳定计算昇腾 NPU 上的 Mish 激活函数。

## 昇腾实现

Mish 的定义是 `x × tanh(softplus(x))`。实现将输入按 4096 个元素分块，用 Triton-Ascend 内核在设备上完成激活计算。

- 以 `exp(-abs(x))` 为中间量，在正、负半轴分别计算等价有理式。这样能保留负数尾部的小量，也避免对大的正数直接求指数。
- FP16、BF16 和 FP32 输入均使用 FP32 计算中间结果，再按原类型写回，保持原张量形状。
- Python 入口处理非连续张量和空输入，最后一块通过掩码读写有效元素。

## 使用

在已配置 CANN、PyTorch、torch_npu 和 Triton-Ascend 的昇腾 Linux 环境中，从仓库根目录安装。

```bash
python -m pip install --no-deps .
```

```python
import torch
import torch_npu
from ascend_mish import mish

x = torch.tensor([-20.0, -1.0, 0.0, 2.0], device="npu", dtype=torch.float32)
y = mish(x)
```

[算子入口](ascend_mish/operator.py) · [Triton 内核](ascend_mish/kernel.py)


## 接口来源

算子接口来自 CANN Bench。仓库保留原始接口定义和随附许可。 [接口定义](spec/proto.yaml) · [上游版本](https://gitcode.com/cann/cann-bench/tree/be5b09b86dd25b9315d60c7d2ad9c6613d11d913/tasks/level1/mish) · [许可证](LICENSE)
