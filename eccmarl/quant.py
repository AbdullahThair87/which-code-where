"""
quant.py — the fake-quantisation engine (bit-exact INT-8 weights, float forward).

Weights are stored as genuine INT-8 integers in a buffer (`qweight`), so every
injected fault is a real two's-complement bit flip of the stored code word. The
forward pass dequantises on the fly (w = s * q) and runs a float conv/linear, so
the same model runs on CPU and CUDA — PyTorch's real quantised kernels are
CPU-only, which made fault-injection sweeps crawl.

Scheme: weight-only, per-tensor symmetric, s = max|W| / 127, q in [-127, 127],
zero-point 0, no calibration. BatchNorm is folded into the preceding conv first.
Activations stay float (see Limitations in the paper).

Ported from the original `stage1/fake_quant_ops.py` + the fusion helpers of
`stage1/model_loader.py`, including the fix for torchvision's shared-ReLU
BasicBlock (the post-residual ReLU is applied functionally after fusion).
Behaviour on ResNet is unchanged, so INT-8 weights match the published runs.
VGG conv/BN/ReLU triples are now fused as well (they were left unfused before,
which quantised pre-BN weights).
"""

from __future__ import annotations

import copy
import types
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_per_tensor_symmetric(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    s = (w.abs().max() / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(w / s), -127, 127).to(torch.int8)
    return q, s.to(torch.float32)


class _FakeQuantBase(nn.Module):
    qweight: torch.Tensor
    w_scale: torch.Tensor

    def _init_buffers(self, qweight, w_scale, bias):
        self.register_buffer("qweight", qweight.to(torch.int8))
        self.register_buffer("w_scale", w_scale.to(torch.float32).reshape(()))
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).clone())
        else:
            self.bias = None

    def dequant(self) -> torch.Tensor:
        return self.qweight.to(torch.float32) * self.w_scale

    @property
    def weight(self) -> torch.Tensor:   # read-only float view (for tooling)
        return self.dequant()


class FakeQuantConv2d(_FakeQuantBase):
    def __init__(self, conv: nn.Conv2d, fused_relu: bool = False):
        super().__init__()
        q, s = quantize_per_tensor_symmetric(conv.weight.detach())
        self._init_buffers(q, s, conv.bias)
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.in_channels, self.out_channels = conv.in_channels, conv.out_channels
        self.kernel_size = conv.kernel_size
        self.fused_relu = fused_relu

    def forward(self, x):
        out = F.conv2d(x, self.dequant(), self.bias, self.stride, self.padding,
                       self.dilation, self.groups)
        return F.relu(out, inplace=True) if self.fused_relu else out


class FakeQuantLinear(_FakeQuantBase):
    def __init__(self, lin: nn.Linear, fused_relu: bool = False):
        super().__init__()
        q, s = quantize_per_tensor_symmetric(lin.weight.detach())
        self._init_buffers(q, s, lin.bias)
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.fused_relu = fused_relu

    def forward(self, x):
        out = F.linear(x, self.dequant(), self.bias)
        return F.relu(out, inplace=True) if self.fused_relu else out


FAKE_QUANT_TYPES = (FakeQuantConv2d, FakeQuantLinear)


# ---------------------------------------------------------------------------
# BN folding / fusion
# ---------------------------------------------------------------------------

def _fused_basicblock_forward(self, x):
    identity = x
    out = self.conv2(self.conv1(x))
    if self.downsample is not None:
        identity = self.downsample(x)
    # torchvision's BasicBlock shares ONE nn.ReLU for the mid-block and the
    # post-add activation; fusing it into conv1 replaces `self.relu` with
    # Identity, which would silently drop this ReLU (accuracy collapses to ~9%).
    return torch.relu(out + identity)


def _fused_bottleneck_forward(self, x):
    identity = x
    out = self.conv3(self.conv2(self.conv1(x)))
    if self.downsample is not None:
        identity = self.downsample(x)
    return torch.relu(out + identity)       # shared nn.ReLU, see BasicBlock above


def _fuse_resnet(model: nn.Module) -> None:
    from torchvision.models.resnet import BasicBlock, Bottleneck
    from torch.ao.quantization import fuse_modules

    # NOTE: the stem conv1/bn1 is deliberately NOT folded — the original
    # pipeline only fused BasicBlocks, and keeping that makes the INT-8 stem
    # weights (and therefore P_0 = 0.9506 on the test split) identical to the
    # published runs. The stem BN stays a float module.
    for module in model.modules():
        if isinstance(module, BasicBlock):
            fuse_modules(module, [["conv1", "bn1", "relu"], ["conv2", "bn2"]], inplace=True)
            if module.downsample is not None:
                fuse_modules(module.downsample, [["0", "1"]], inplace=True)
            module.forward = types.MethodType(_fused_basicblock_forward, module)
        elif isinstance(module, Bottleneck):
            # ImageNet ResNet-50: fold every BN of the bottleneck; the stem stays
            # float as for ResNet-18 (see note above)
            fuse_modules(module, [["conv1", "bn1", "relu"], ["conv2", "bn2"], ["conv3", "bn3"]],
                         inplace=True)
            module.conv2 = nn.Sequential(module.conv2, nn.ReLU())
            if module.downsample is not None:
                fuse_modules(module.downsample, [["0", "1"]], inplace=True)
            module.forward = types.MethodType(_fused_bottleneck_forward, module)


def _fuse_sequential_conv_bn_relu(seq: nn.Sequential) -> None:
    from torch.ao.quantization import fuse_modules

    groups, mods, i = [], list(seq.children()), 0
    while i < len(mods) - 1:
        if isinstance(mods[i], nn.Conv2d) and isinstance(mods[i + 1], nn.BatchNorm2d):
            if i + 2 < len(mods) and isinstance(mods[i + 2], nn.ReLU):
                groups.append([str(i), str(i + 1), str(i + 2)])
                i += 3
                continue
            groups.append([str(i), str(i + 1)])
            i += 2
            continue
        i += 1
    if groups:
        fuse_modules(seq, groups, inplace=True)


def _replace_leaves(model: nn.Module) -> int:
    import torch.ao.nn.intrinsic as nni

    n = 0
    for name, child in list(model.named_children()):
        if isinstance(child, nni.ConvReLU2d):
            setattr(model, name, FakeQuantConv2d(child[0], fused_relu=True)); n += 1
        elif isinstance(child, nn.Conv2d):
            setattr(model, name, FakeQuantConv2d(child)); n += 1
        elif isinstance(child, nn.Linear):
            setattr(model, name, FakeQuantLinear(child)); n += 1
        else:
            n += _replace_leaves(child)
    return n


def fuse_float(fp_model: nn.Module) -> nn.Module:
    """FP32 model -> BN-folded FP32 model (a copy). Idempotent: fusing an
    already-fused model is a no-op, because no Conv->BN pairs remain."""
    from torchvision.models.resnet import ResNet

    m = copy.deepcopy(fp_model).cpu().eval()
    if isinstance(m, ResNet):
        _fuse_resnet(m)
    for mod in list(m.modules()):
        if isinstance(mod, nn.Sequential):
            _fuse_sequential_conv_bn_relu(mod)
    return m


def build_fake_quant_model(fp_model: nn.Module, device: Optional[torch.device] = None) -> nn.Module:
    """FP32 model -> BN-folded, fake-quantised INT-8 model on `device`."""
    m = fuse_float(fp_model)
    _replace_leaves(m)
    return m.to(device or torch.device("cpu")).eval()


class PerTensorSTE(nn.Module):
    """Weight parametrisation for quantisation-aware fine-tuning: the forward
    pass sees exactly the INT-8 weights FakeQuantConv2d/Linear will store
    (per-tensor symmetric, s = max|W|/127), gradients pass straight through."""

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        s = (w.detach().abs().max() / 127.0).clamp_min(1e-8)
        return w + (torch.clamp(torch.round(w / s), -127, 127) * s - w).detach()


def weight_layers(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Every fake-quantised weight layer, in module (= forward, = memory) order."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, FAKE_QUANT_TYPES)]


def snapshot_int8(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {n: m.qweight.detach().clone() for n, m in weight_layers(model)}


def restore_int8(model: nn.Module, snapshot: Dict[str, torch.Tensor]) -> None:
    mods = dict(weight_layers(model))
    for n, q in snapshot.items():
        mods[n].qweight.copy_(q)
