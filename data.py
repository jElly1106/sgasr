from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class FundusDataset(Dataset):
    def __init__(self, df, data_root, transform):
        self.paths = [Path(data_root) / p for p in df["processed_image_path"]]
        self.labels = df["label_mapped"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_classification_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def prepare_dataloaders(fold_csv, data_root, img_size, batch_size, num_workers):
    df = pd.read_csv(fold_csv)
    split = "split" if "split" in df else "split_group"
    if not df["label_mapped"].isin(range(5)).all():
        raise ValueError("Expected integer grades 0 through 4.")
    train_tf, eval_tf = get_classification_transforms(img_size)
    loaders = []
    for name in ("train", "val", "test"):
        rows = df[df[split] == name]
        if rows.empty:
            raise ValueError(f"Missing {name} rows in {fold_csv}")
        dataset = FundusDataset(rows, data_root, train_tf if name == "train" else eval_tf)
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=name == "train",
                                  num_workers=num_workers, pin_memory=torch.cuda.is_available()))
    return (*loaders, df[df[split] == "train"])


def compute_class_weights(train_df: pd.DataFrame, num_classes: int, device: torch.device) -> torch.Tensor:
    labels = train_df["label_mapped"].astype(int).values
    class_counts = np.bincount(labels, minlength=num_classes).astype(np.float64)

    class_weights = 1.0 / np.sqrt(class_counts + 1e-6)
    class_weights = class_weights / class_weights.sum() * num_classes
    return torch.tensor(class_weights, dtype=torch.float32, device=device)
