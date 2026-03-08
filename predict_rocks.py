#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


def main() -> None:
    parser = argparse.ArgumentParser(description="加载微调后的 ResNet50，对单张岩石图片做分类预测")
    parser.add_argument("--ckpt", type=str, required=True, help="train_rocks.py 保存的 best.pt")
    parser.add_argument("--image", type=str, required=True, help="要预测的图片路径")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu", help="cpu / cuda")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    img_path = Path(args.image)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"ckpt 不存在：{ckpt_path}")
    if not img_path.exists():
        raise FileNotFoundError(f"image 不存在：{img_path}")

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    classes = ckpt.get("classes")
    num_classes = int(ckpt.get("num_classes"))

    # 构建同结构模型并加载权重
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()

    # 与训练保持一致的 normalize（使用 ImageNet mean/std 常数）
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    img = Image.open(str(img_path)).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    topk = max(1, min(args.topk, probs.numel()))
    values, indices = torch.topk(probs, k=topk)

    print(f"image: {img_path}")
    for rank, (p, idx) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        name = str(idx)
        if isinstance(classes, list) and 0 <= idx < len(classes):
            name = classes[idx]
        print(f"Top{rank}: {name}\tprob={p:.4f}")


if __name__ == "__main__":
    main()

