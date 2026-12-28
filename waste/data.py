"""Load TrashNet and split it without leaking look-alike photos.

TrashNet photos were taken in sequence, so neighbouring files (glass12.jpg,
glass13.jpg) often look alike. A plain random split puts such neighbours in both
train and test and makes the score look better than it is. Here, every run of
BLOCK_SIZE consecutive files goes to a single split.
"""
import random
import re
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "trashnet"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
BLOCK_SIZE = 10
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def file_number(path):
    return int(re.search(r"(\d+)$", Path(path).stem).group(1))


def assign_blocks(numbers, seed):
    """Map each block of consecutive file numbers to train, val or test."""
    blocks = sorted({n // BLOCK_SIZE for n in numbers})
    random.Random(seed).shuffle(blocks)
    n_val = round(len(blocks) * FRACTIONS["val"])
    n_test = round(len(blocks) * FRACTIONS["test"])
    return {b: "val" if i < n_val else "test" if i < n_val + n_test else "train"
            for i, b in enumerate(blocks)}


def make_splits(data_dir=DATA_DIR, seed=42):
    """Return {"train": [(path, label), ...], "val": ..., "test": ...}."""
    splits = {name: [] for name in FRACTIONS}
    for label, cls in enumerate(CLASSES):
        files = sorted((Path(data_dir) / cls).glob("*.jpg"), key=file_number)
        if not files:
            raise FileNotFoundError(f"No images in {Path(data_dir) / cls}. See README: Get the data.")
        where = assign_blocks([file_number(f) for f in files], seed + label)
        for f in files:
            splits[where[file_number(f) // BLOCK_SIZE]].append((f, label))
    return splits


def eval_transform():
    return v2.Compose([
        v2.Resize((224, 224), antialias=True),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD),
    ])


def train_transform():
    return v2.Compose([
        v2.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True),
        v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD),
    ])


class WasteDataset(torch.utils.data.Dataset):
    """Keeps shrunken images in memory, so later epochs skip JPEG decoding."""

    def __init__(self, items, transform):
        self.labels = [label for _, label in items]
        self.transform = transform
        self.images = []
        for path, _ in items:
            with Image.open(path) as im:
                self.images.append(im.convert("RGB").resize((256, 256)))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]
