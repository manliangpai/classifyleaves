"""
对 data/test.csv 中的图片批量推理，生成与 sample_submission.csv 同格式的 submission.csv。

列格式：image,label（image 为相对路径如 images/18353.jpg，label 为类别名字符串）

默认：自动使用 K 折全部最优权重（outputs/checkpoints/fold0_best.pth … fold{n-1}_best.pth），
对每张图将各模型 logits 相加后取 argmax（与对 logits 平均再 argmax 等价）。

仅单个权重时：
  python src/submission.py --ckpt outputs/checkpoints/fold0_best.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from datasets.leaves_dataset import build_test_dataloader
from models.resnet_transfer import build_resnet18


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="对 test.csv 推理并写出 submission.csv")
    p.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="若指定则只使用该单个 checkpoint；不指定则自动加载 ckpt_dir 下全部折的 fold*_best.pth 做集成",
    )
    p.add_argument(
        "--ckpt_dir",
        type=str,
        default="outputs/checkpoints",
        help="K 折权重所在目录（与 train.py 保存路径一致）",
    )
    p.add_argument(
        "--n_splits",
        type=int,
        default=5,
        help="折数；会依次加载 fold0_best.pth … fold{n_splits-1}_best.pth",
    )
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--test_csv", type=str, default="data/test.csv")
    p.add_argument(
        "--out",
        type=str,
        default="output/submission.csv",
        help="输出 CSV 路径（默认 output/submission.csv）",
    )
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    return p.parse_args()


def resolve_ckpt_paths(args: argparse.Namespace) -> list[Path]:
    if args.ckpt:
        p = Path(args.ckpt)
        if not p.is_file():
            raise FileNotFoundError(f"checkpoint 不存在: {p}")
        return [p]

    ckpt_dir = Path(args.ckpt_dir)
    paths: list[Path] = []
    for i in range(args.n_splits):
        p = ckpt_dir / f"fold{i}_best.pth"
        if not p.is_file():
            raise FileNotFoundError(
                f"缺少第 {i} 折权重（期望存在）: {p}\n"
                f"请先完成 {args.n_splits} 折训练，或使用 --ckpt 指定单个权重。"
            )
        paths.append(p)
    return paths


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_paths = resolve_ckpt_paths(args)

    checkpoints: list[dict] = [torch.load(str(p), map_location="cpu") for p in ckpt_paths]
    ref = checkpoints[0]["class_to_idx"]
    for p, ck in zip(ckpt_paths[1:], checkpoints[1:]):
        if ck["class_to_idx"] != ref:
            raise ValueError(
                "多个 checkpoint 的 class_to_idx 不一致，无法集成："
                "请确认均由同一 train.csv / 同一套标签映射训练得到。差异文件："
                f"{p}"
            )
    class_to_idx = ref
    states = [ck["model_state"] for ck in checkpoints]
    idx_to_class = {int(idx): name for name, idx in class_to_idx.items()}
    num_classes = len(class_to_idx)

    model = build_resnet18(num_classes=num_classes, pretrained=False)
    model.to(device)
    model.eval()

    test_df = pd.read_csv(args.test_csv)
    if "image" not in test_df.columns:
        raise ValueError(f"{args.test_csv} 必须包含 image 列")

    loader = build_test_dataloader(
        csv_path=args.test_csv,
        data_root=args.data_root,
        transform=None,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    rows: list[dict[str, str]] = []
    with torch.no_grad():
        for images, rel_paths in loader:
            images = images.to(device, non_blocking=True)
            logits_sum = None
            for state in states:
                model.load_state_dict(state)
                out = model(images)
                logits_sum = out if logits_sum is None else logits_sum + out
            assert logits_sum is not None
            pred_ids = logits_sum.argmax(dim=1).cpu().tolist()

            if isinstance(rel_paths, str):
                rel_paths = [rel_paths]
            for rel_path, pid in zip(rel_paths, pred_ids):
                label_name = idx_to_class[int(pid)]
                rows.append({"image": rel_path, "label": label_name})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows, columns=["image", "label"])
    out_df.to_csv(out_path, index=False)

    mode = f"ensemble x{len(states)}" if len(states) > 1 else "single"
    print(f"device={device} mode={mode}")
    for p in ckpt_paths:
        print(f"  loaded: {p}")
    print(f"wrote {len(out_df)} rows -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
