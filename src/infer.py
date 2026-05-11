"""
在 train.csv 的子集上做推理：打印每张图的真实类别与预测类别（用于检查模型/权重）。

用法示例：
  python src/infer.py --ckpt outputs/checkpoints/fold0_best.pth --num_samples 20
  python src/infer.py --ckpt outputs/checkpoints/fold0_best.pth --indices 0,1,2,3,5
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from datasets.leaves_dataset import LeavesTrainDataset, default_eval_transform
from models.resnet_transfer import build_resnet18


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="对 train.csv 子集推理，对比真实标签与预测标签")
    p.add_argument("--ckpt", type=str, required=True, help="checkpoint 路径，例如 outputs/checkpoints/fold0_best.pth")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--train_csv", type=str, default="data/train.csv")
    p.add_argument(
        "--num_samples",
        type=int,
        default=16,
        help="从 train.csv 中随机抽多少条（与 --indices 二选一；若同时给了 --indices 则忽略此项）",
    )
    p.add_argument(
        "--indices",
        type=str,
        default="",
        help="逗号分隔的行号（对 pandas 读入后的 0-based 行索引，与 Dataset 一致），例如 0,1,2,10",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device)
    class_to_idx: dict[str, int] = ckpt["class_to_idx"]
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}
    num_classes = len(class_to_idx)

    model = build_resnet18(num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    df = pd.read_csv(args.train_csv)
    n_total = len(df)
    if args.indices.strip():
        row_indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        for i in row_indices:
            if not (0 <= i < n_total):
                raise ValueError(f"行索引越界: {i}，有效范围 [0, {n_total - 1}]")
    else:
        k = min(args.num_samples, n_total)
        row_indices = random.sample(range(n_total), k=k)

    full_ds = LeavesTrainDataset(
        csv_path=args.train_csv,
        data_root=args.data_root,
        transform=default_eval_transform(),
        class_to_idx=class_to_idx,
    )
    subset = Subset(full_ds, row_indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print(f"device={device} ckpt={ckpt_path} samples={len(row_indices)}")
    print("-" * 100)

    correct = 0
    offset = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels_dev).sum().item())

            preds_np = preds.cpu().numpy()
            labels_np = labels.numpy()

            for j in range(images.size(0)):
                row_i = row_indices[offset + j]
                row = df.iloc[row_i]
                rel_path = row["image"]
                true_name = row["label"]
                pred_id = int(preds_np[j])
                true_id = int(labels_np[j])
                pred_name = idx_to_class[pred_id]
                ok = "OK" if pred_id == true_id else "XX"
                print(f"{ok}  row={row_i}  image={rel_path}")
                print(f"    true: {true_name} (id={true_id})")
                print(f"    pred: {pred_name} (id={pred_id})")

            offset += images.size(0)

    print("-" * 100)
    acc = correct / len(row_indices) if row_indices else 0.0
    print(f"子集准确率: {correct}/{len(row_indices)} = {acc:.4f}")


if __name__ == "__main__":
    main()
