"""
models.py — FP32 architecture registry (32x32 inputs; 10 or 100 classes).

    resnet18     ResNet(BasicBlock, [2,2,2,2])  — the paper's target, 21 weight layers
    mini_resnet  ResNet(BasicBlock, [1,1,1,1])  — fast smoke model, 13 weight layers
    vgg          CIFAR-style VGG-11             — second architecture (E4/E5)
    mini_vgg     3-block VGG                    — fast smoke model
    mobilenetv2  CIFAR-style MobileNetV2 (stride-1 stem, stage-2 stride 1),
                 53 weight layers incl. 17 depthwise convs — second-network study

Carried over unchanged from the original `stage1/models.py` so checkpoints and
INT-8 weights are bit-identical to the ones the published results used.
"""

from __future__ import annotations

from typing import Callable, Dict

import torch
import torch.nn as nn
import torchvision
from torchvision.models.resnet import BasicBlock, ResNet


def _adapt_for_cifar(model: ResNet, num_classes: int, in_channels: int = 3) -> ResNet:
    """3x3 stride-1 stem, no max-pool, 10-way head."""
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_cifar_resnet18(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    return _adapt_for_cifar(torchvision.models.resnet18(weights=None), num_classes, in_channels)


def build_mini_resnet(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    return _adapt_for_cifar(ResNet(BasicBlock, [1, 1, 1, 1], num_classes=num_classes),
                            num_classes, in_channels)


_VGG11_CFG = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
_MINI_VGG_CFG = [32, "M", 64, "M", 128, "M"]


class _VGG(nn.Module):
    """CIFAR-style VGG: conv/BN/ReLU/max-pool stack, global average pool, one
    Linear head (not the ImageNet 4096-unit head, which would dominate the
    redundancy accounting)."""

    def __init__(self, cfg, num_classes: int, in_channels: int):
        super().__init__()
        layers, c = [], in_channels
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers += [nn.Conv2d(c, v, kernel_size=3, padding=1, bias=False),
                           nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                c = v
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        return self.fc(torch.flatten(self.avgpool(self.features(x)), 1))


def build_cifar_vgg(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    return _VGG(_VGG11_CFG, num_classes, in_channels)


def build_mini_vgg(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    return _VGG(_MINI_VGG_CFG, num_classes, in_channels)


def build_cifar_mobilenetv2(num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    """torchvision MobileNetV2 (width 1.0) adapted to 32x32 inputs the usual way:
    stride-1 stem and stride 1 in the second stage, so the last feature map is
    4x4. Conv2dNormActivation blocks keep ReLU6; conv+BN pairs are folded by
    quant._fuse_sequential_conv_bn_relu (ReLU6 stays a float module)."""
    setting = [[1, 16, 1, 1], [6, 24, 2, 1], [6, 32, 3, 2], [6, 64, 4, 2],
               [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]
    m = torchvision.models.mobilenet_v2(weights=None, num_classes=num_classes,
                                        inverted_residual_setting=setting)
    stem = m.features[0][0]
    m.features[0][0] = nn.Conv2d(in_channels, stem.out_channels, 3, 1, 1, bias=False)
    return m


MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "resnet18": build_cifar_resnet18,
    "mini_resnet": build_mini_resnet,
    "vgg": build_cifar_vgg,
    "mini_vgg": build_mini_vgg,
    "mobilenetv2": build_cifar_mobilenetv2,
}

NUM_CLASSES = {"cifar10": 10, "mnist": 10, "synthetic": 10, "cifar100": 100, "imagenetv2": 1000}


def num_classes(dataset: str) -> int:
    return NUM_CLASSES[dataset]

# (model, dataset) pairs with a downloadable pretrained checkpoint.
PRETRAINED_URLS = {
    ("resnet18", "cifar10"): (
        "https://huggingface.co/jaeunglee/resnet18-cifar10-unlearning/resolve/main/"
        "resnet18_cifar10_full.pth"
    ),
}


def build_model(name: str, num_classes: int = 10, in_channels: int = 3) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes, in_channels)


def has_pretrained(name: str, dataset: str) -> bool:
    return (name, dataset) in PRETRAINED_URLS
