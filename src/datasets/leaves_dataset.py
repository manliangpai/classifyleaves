from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    # Convert PIL image (H, W, C) in [0,255] to float tensor (C, H, W) in [0,1].
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_train_transform() -> Callable:
    """
    Dataset 输入已经是 224x224，因此不做 Resize/CenterCrop。
    """
    return T.Compose(
        [
            T.RandomHorizontalFlip(p=0.5),
            # 轻微的颜色抖动，提升对光照变化的鲁棒性
            T.RandomApply(
                [T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)],
                p=0.2,
            ),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def default_eval_transform() -> Callable:
    """
    验证/测试用固定预处理：只转 tensor + 归一化。
    """
    return T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def read_labeled_dataframe(csv_path: str | Path) -> pd.DataFrame:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    required_cols = {"image", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"{csv_path} must contain columns: {required_cols}")
    return df


def build_class_to_idx(df: pd.DataFrame) -> dict[str, int]:
    class_names = sorted(df["label"].unique().tolist())
    return {name: idx for idx, name in enumerate(class_names)}


def make_kfold_indices(
    df: pd.DataFrame,
    class_to_idx: dict[str, int],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2 for K-fold cross validation.")

    y = df["label"].map(class_to_idx).to_numpy()
    all_indices = np.arange(len(df))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(all_indices, y))


class LeavesTrainDataset(Dataset):
    """
    Read training samples from train.csv with columns: image,label.
    Returns (image_tensor_or_pil, label_id).
    """

    def __init__(
        self,
        csv_path: str | Path,
        data_root: str | Path,
        transform: Optional[Callable] = None,
        class_to_idx: Optional[dict[str, int]] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.data_root = Path(data_root)
        self.transform = transform

        self.df = read_labeled_dataframe(self.csv_path)

        if class_to_idx is None:
            self.class_to_idx = build_class_to_idx(self.df)
        else:
            self.class_to_idx = class_to_idx

        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        rel_image_path = row["image"]
        label_name = row["label"]

        image_path = self.data_root / rel_image_path
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        label_id = self.class_to_idx[label_name]

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = pil_to_tensor(image)

        return image, label_id


class LeavesTestDataset(Dataset):
    """
    Read test samples from test.csv with column: image.
    Returns (image_tensor_or_pil, image_name).
    """

    def __init__(
        self,
        csv_path: str | Path,
        data_root: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.data_root = Path(data_root)
        self.transform = transform

        self.df = pd.read_csv(self.csv_path)
        required_cols = {"image"}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(f"{self.csv_path} must contain columns: {required_cols}")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        rel_image_path = row["image"]

        image_path = self.data_root / rel_image_path
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = pil_to_tensor(image)

        return image, rel_image_path


def build_train_dataloader(
    csv_path: str | Path,
    data_root: str | Path,
    transform: Optional[Callable] = None,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> tuple[DataLoader, dict[str, int]]:
    if transform is None:
        transform = default_train_transform()
    dataset = LeavesTrainDataset(
        csv_path=csv_path,
        data_root=data_root,
        transform=transform,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return dataloader, dataset.class_to_idx


def build_kfold_dataloaders(
    csv_path: str | Path,
    data_root: str | Path,
    fold_index: int = 0,
    n_splits: int = 5,
    train_transform: Optional[Callable] = None,
    val_transform: Optional[Callable] = None,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    """
    Build train/val dataloaders for K-fold cross validation.
    """
    csv_path = Path(csv_path)
    df = read_labeled_dataframe(csv_path)
    class_to_idx = build_class_to_idx(df)
    split_indices = make_kfold_indices(
        df=df,
        class_to_idx=class_to_idx,
        n_splits=n_splits,
        seed=seed,
    )
    if not (0 <= fold_index < n_splits):
        raise ValueError(f"fold_index must be in [0, {n_splits - 1}], got {fold_index}.")
    train_idx, val_idx = split_indices[fold_index]

    if train_transform is None:
        train_transform = default_train_transform()
    if val_transform is None:
        val_transform = default_eval_transform()

    train_dataset_full = LeavesTrainDataset(
        csv_path=csv_path,
        data_root=data_root,
        transform=train_transform,
        class_to_idx=class_to_idx,
    )
    val_dataset_full = LeavesTrainDataset(
        csv_path=csv_path,
        data_root=data_root,
        transform=val_transform,
        class_to_idx=class_to_idx,
    )

    train_dataset = Subset(train_dataset_full, train_idx.tolist())
    val_dataset = Subset(val_dataset_full, val_idx.tolist())

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, class_to_idx


def build_test_dataloader(
    csv_path: str | Path,
    data_root: str | Path,
    transform: Optional[Callable] = None,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    if transform is None:
        transform = default_eval_transform()
    dataset = LeavesTestDataset(
        csv_path=csv_path,
        data_root=data_root,
        transform=transform,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return dataloader
