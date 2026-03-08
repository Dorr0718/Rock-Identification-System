#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet50_Weights


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str
    out: str = "checkpoints/best.pt"
    epochs: int = 10
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_split: float = 0.2
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"  # auto / cpu / cuda
    freeze_backbone: bool = True


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy_top1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == targets).float().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description="用 ImageFolder 数据微调 ResNet50（岩石分类）")
    parser.add_argument("--data-dir", type=str, required=True, help="数据目录：每个类别一个子文件夹")
    parser.add_argument("--out", type=str, default="checkpoints/best.pt", help="保存 best checkpoint 的路径")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.2, help="验证集占比（0~1）")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    parser.add_argument("--unfreeze-backbone", action="store_true", help="不冻结 backbone（全量微调）")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_dir=args.data_dir,
        out=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_split=args.val_split,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        freeze_backbone=not args.unfreeze_backbone,
    )

    set_seed(cfg.seed)
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")

    data_dir = Path(cfg.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir 不存在：{data_dir}")

    # 使用 ImageNet 预训练的 ResNet50 权重
    weights = ResNet50_Weights.DEFAULT
    # 部分 torchvision 版本的 weights.meta 可能没有 mean/std，这里直接使用标准 ImageNet 均值/方差常数
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    preprocess_train = transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )
    preprocess_val = transforms.Compose(
        [
            transforms.Lambda(lambda img: img.convert("RGB")),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )

    # ImageFolder：你的目录结构应该是 data_dir/class_x/*.jpg
    # 先用“无 transform”的 dataset 获取样本列表与类别信息，再用相同 indices 在 train/val 各自的数据集上应用不同 transform。
    base_ds = datasets.ImageFolder(root=str(data_dir))
    num_classes = len(base_ds.classes)
    if num_classes < 2:
        raise ValueError(f"检测到类别数过少（{num_classes}）。请确认 data_dir 下至少有 2 个类别子文件夹。")

    # 随机划分 train/val
    n_total = len(base_ds)
    val_size = int(n_total * cfg.val_split)
    train_size = n_total - val_size
    if val_size == 0 or train_size == 0:
        raise ValueError(f"数据量太少无法划分 train/val：len={n_total}, val_split={cfg.val_split}")

    # 生成可复现的划分 indices
    generator = torch.Generator().manual_seed(cfg.seed)
    perm = torch.randperm(n_total, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]

    train_base = datasets.ImageFolder(root=str(data_dir), transform=preprocess_train)
    val_base = datasets.ImageFolder(root=str(data_dir), transform=preprocess_val)
    train_ds = Subset(train_base, train_indices)
    val_ds = Subset(val_base, val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 加载 ImageNet 预训练 ResNet50，并替换分类头
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if cfg.freeze_backbone:
        for name, p in model.named_parameters():
            if not name.startswith("fc."):
                p.requires_grad_(False)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_acc = -1.0
    out_path = Path(cfg.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== 训练配置 ===")
    print(f"device: {device}")
    print(f"data_dir: {data_dir}")
    print(f"num_classes: {num_classes}")
    print(f"train/val: {train_size}/{val_size}")
    print(f"freeze_backbone: {cfg.freeze_backbone}")
    print(f"out: {out_path}")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        train_acc = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            bs = xb.size(0)
            train_loss += loss.item() * bs
            train_acc += accuracy_top1(logits.detach(), yb) * bs

        train_loss /= train_size
        train_acc /= train_size

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                bs = xb.size(0)
                val_loss += loss.item() * bs
                val_acc += accuracy_top1(logits, yb) * bs

        val_loss /= val_size
        val_acc /= val_size

        print(f"[epoch {epoch:03d}/{cfg.epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt = {
                "model": model.state_dict(),
                "num_classes": num_classes,
                "classes": base_ds.classes,
                "class_to_idx": base_ds.class_to_idx,
                "best_val_acc": best_val_acc,
                "epoch": epoch,
            }
            torch.save(ckpt, str(out_path))
            print(f"  保存 best checkpoint: {out_path} (best_val_acc={best_val_acc:.4f})")

    print(f"训练完成。best_val_acc={best_val_acc:.4f}，模型在：{out_path}")


if __name__ == "__main__":
    main()

