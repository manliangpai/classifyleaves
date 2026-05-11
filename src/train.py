"""
训练入口：从 YAML 读默认超参，命令行可覆盖。

运行示例：
  python src/train.py                    # 仅 sanity check
  python src/train.py --do_train       # 正式训练
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from datasets.leaves_dataset import build_kfold_dataloaders
from engine.trainer import evaluate, save_checkpoint, train_one_epoch
from models.resnet_transfer import build_resnet18

METRIC_CSV_FIELDS = [
    "datetime",
    "fold",
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "lr",
    "best_val_acc_so_far",
]


def append_metrics_log_row(log_path: Path, row: dict[str, object]) -> None:
    """追加一行指标；制表符分隔（TSV），便于列对齐。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=METRIC_CSV_FIELDS,
            extrasaction="ignore",
            delimiter="\t",
        )
        if new_file:
            writer.writeheader()
        writer.writerow(row)


CONFIG_KEYS = frozenset(
    {
        "data_root",
        "train_csv",
        "n_splits",
        "fold_index",
        "run_all_folds",
        "epochs",
        "batch_size",
        "num_workers",
        "lr",
        "weight_decay",
        "model",
        "pretrained",
        "seed",
        "output_dir",
    }
)


def build_model(args: argparse.Namespace, num_classes: int) -> nn.Module:
    name = str(getattr(args, "model", "resnet18")).strip().lower()
    if name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=args.pretrained)
    raise ValueError(f"不支持的 model={name!r}，当前仅支持: resnet18")


def load_yaml_config(config_path: Path) -> dict:
    if not config_path.is_file():
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是 YAML 键值字典（mapping）: {config_path}")
    unknown = set(data.keys()) - CONFIG_KEYS
    if unknown:
        print(f"[warn] YAML 中有未识别键，已忽略: {sorted(unknown)}")
    return {k: data[k] for k in data if k in CONFIG_KEYS}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument(
        "--config",
        default="configs/classify_leaves.yaml",
        help="YAML 配置文件路径",
    )
    pre_args, _ = pre.parse_known_args(sys.argv[1:])
    config_path = Path(pre_args.config)
    yaml_defaults = load_yaml_config(config_path)

    p = argparse.ArgumentParser(description="树叶分类训练")
    p.add_argument("--config", default=str(config_path), help="YAML 配置文件路径")
    p.add_argument("--data_root", type=str, default="data", help="数据根目录")
    p.add_argument("--train_csv", type=str, default="data/train.csv")
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--fold_index", type=int, default=0, help="只训练哪一折（0~n_splits-1）")
    p.add_argument("--run_all_folds", action="store_true", help="是否训练所有折")

    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument(
        "--model",
        type=str,
        default="resnet18",
        help="骨干网络；当前仅支持 resnet18",
    )
    p.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否使用 ImageNet 预训练（可用 --pretrained / --no-pretrained）",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="outputs", help="输出根目录")
    p.add_argument("--do_train", action="store_true", help="正式训练；不加则只做 sanity check")

    p.set_defaults(**yaml_defaults)
    return p.parse_args()


def train_one_fold(
    *,
    fold_index: int,
    args: argparse.Namespace,
    device: torch.device,
    log_csv: Path,
) -> float:
    train_loader, val_loader, class_to_idx = build_kfold_dataloaders(
        csv_path=args.train_csv,
        data_root=args.data_root,
        fold_index=fold_index,
        n_splits=args.n_splits,
        train_transform=None,
        val_transform=None,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
    )
    num_classes = len(class_to_idx)

    model = build_model(args, num_classes=num_classes)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_val_acc = -1.0
    ckpt_dir = Path(args.output_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )
        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"[fold {fold_index}] epoch {epoch}: "
            f"train_loss={train_stats['loss']:.4f} train_acc={train_stats['acc']:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = ckpt_dir / f"fold{fold_index}_best.pth"
            save_checkpoint(
                {
                    "fold_index": fold_index,
                    "epoch": epoch,
                    "best_val_acc": best_val_acc,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "class_to_idx": class_to_idx,
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"[fold {fold_index}] saved best checkpoint to {ckpt_path}")

        lr = float(optimizer.param_groups[0]["lr"])
        append_metrics_log_row(
            log_csv,
            {
                "datetime": datetime.now().replace(microsecond=0).isoformat(),
                "fold": fold_index,
                "epoch": epoch,
                "train_loss": f"{train_stats['loss']:.6f}",
                "train_acc": f"{train_stats['acc']:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_acc": f"{val_acc:.6f}",
                "lr": f"{lr:.8f}",
                "best_val_acc_so_far": f"{best_val_acc:.6f}",
            },
        )

    return best_val_acc


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    if not args.do_train:
        train_loader, val_loader, class_to_idx = build_kfold_dataloaders(
            csv_path=args.train_csv,
            data_root=args.data_root,
            fold_index=args.fold_index,
            n_splits=args.n_splits,
            train_transform=None,
            val_transform=None,
            batch_size=min(4, args.batch_size),
            num_workers=0,
            pin_memory=False,
            seed=args.seed,
        )
        num_classes = len(class_to_idx)
        model = build_model(args, num_classes=num_classes).to(device)
        images, labels = next(iter(train_loader))
        images = images.to(device, non_blocking=True)
        logits = model(images)
        print(f"[sanity check] num_classes={num_classes}")
        print(f"[sanity check] images.shape={tuple(images.shape)} labels.shape={tuple(labels.shape)}")
        print(f"[sanity check] logits.shape={tuple(logits.shape)}")
        print("sanity check done. 若要训练：加上 --do_train")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_run_dir = Path(args.output_dir) / "logs" / f"run_{stamp}"
    log_run_dir.mkdir(parents=True, exist_ok=True)
    log_tsv = log_run_dir / "metrics.tsv"

    config_src = Path(args.config)
    if config_src.is_file():
        shutil.copy2(config_src, log_run_dir / config_src.name)
    else:
        print(f"[warn] 未找到配置文件，已跳过复制: {config_src.resolve()}")

    print(f"本次运行日志目录: {log_run_dir.resolve()}")
    print(f"指标文件（TSV）: {log_tsv.resolve()}")

    if args.run_all_folds:
        bests = []
        for fold_index in range(args.n_splits):
            bests.append(
                train_one_fold(
                    fold_index=fold_index,
                    args=args,
                    device=device,
                    log_csv=log_tsv,
                )
            )
        print("all folds done. best accs:", bests)
        print("mean best acc:", float(np.mean(bests)))
    else:
        best_acc = train_one_fold(
            fold_index=args.fold_index,
            args=args,
            device=device,
            log_csv=log_tsv,
        )
        print(f"done. fold {args.fold_index} best_val_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()
