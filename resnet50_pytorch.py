#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ResNet50深度解析：原理、结构与PyTorch实现
来源：https://blog.csdn.net/Chuck0415/article/details/146167848
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
import torch.nn as nn

def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """3x3 卷积（带 padding），不带 bias（与 BN 搭配）"""
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 卷积，不带 bias（与 BN 搭配）"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    """ResNet50/101/152 使用的 Bottleneck 残差块（expansion=4）

    结构：1x1(降维) -> 3x3 -> 1x1(升维)，最后一层不做 ReLU，
    与 shortcut 相加后再 ReLU。
    """

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        width = planes

        self.conv1 = conv1x1(inplanes, width, stride=1)
        self.bn1 = nn.BatchNorm2d(width)

        self.conv2 = conv3x3(width, width, stride=stride)
        self.bn2 = nn.BatchNorm2d(width)

        self.conv3 = conv1x1(width, planes * self.expansion, stride=1)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    """最小可用的 ResNet 实现（这里用于 ResNet50）"""

    def __init__(self, layers: list[int], num_classes: int = 1000) -> None:
        super().__init__()
        self.inplanes = 64

        self.conv1 = nn.Conv2d(
            3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet50: [3, 4, 6, 3]
        self.layer1 = self._make_layer(planes=64, blocks=layers[0], stride=1)
        self.layer2 = self._make_layer(planes=128, blocks=layers[1], stride=2)
        self.layer3 = self._make_layer(planes=256, blocks=layers[2], stride=2)
        self.layer4 = self._make_layer(planes=512, blocks=layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        outplanes = planes * Bottleneck.expansion
        if stride != 1 or self.inplanes != outplanes:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, outplanes, stride=stride),
                nn.BatchNorm2d(outplanes),
            )

        layers: list[nn.Module] = []
        layers.append(Bottleneck(self.inplanes, planes, stride=stride, downsample=downsample))
        self.inplanes = outplanes
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.inplanes, planes, stride=1, downsample=None))

        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet50(num_classes: int = 1000) -> ResNet:
    return ResNet(layers=[3, 4, 6, 3], num_classes=num_classes)


@dataclass(frozen=True)
class DemoConfig:
    batch_size: int = 1
    num_classes: int = 1000
    image_size: int = 224
    device: str = "cpu"

def main():
    """主函数：演示 ResNet50 的前向推理（随机输入）"""
    parser = argparse.ArgumentParser(description="ResNet50(手写) 结构与前向推理演示")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", type=str, default="cpu", help="cpu / cuda")
    parser.add_argument("--print-model", action="store_true", help="打印完整模型结构（输出很长）")
    args = parser.parse_args()

    cfg = DemoConfig(
        batch_size=args.batch_size,
        num_classes=args.num_classes,
        image_size=args.image_size,
        device=args.device,
    )

    device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")

    print("=== ResNet50（手写实现）前向推理演示 ===")
    print(f"device: {device}")

    net = resnet50(num_classes=cfg.num_classes).to(device).eval()

    # 创建随机输入张量，模拟一张 image_size × image_size 的 RGB 图像
    x = torch.randn(cfg.batch_size, 3, cfg.image_size, cfg.image_size, device=device)
    print(f"输入张量形状: {tuple(x.shape)}")
    
    with torch.no_grad():
        y = net(x)
    print(f"输出张量形状: {tuple(y.shape)}")
    
    # 参数量（标准 ResNet50(num_classes=1000) 约 25.6M）
    total_params = sum(p.numel() for p in net.parameters())
    print(f"模型总参数量: {total_params/1e6:.2f}M")
    
    if args.print_model:
        # 打印模型结构（输出很长）
    print("\n=== 模型结构 ===")
    print(net)

if __name__ == '__main__':
    main()