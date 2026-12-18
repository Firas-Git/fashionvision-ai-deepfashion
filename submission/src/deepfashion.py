"""DeepFashion category and masked attribute workflow.

This module uses an independent data root and checkpoint namespace. It never
loads or writes the Fashion-MNIST checkpoints under ``models/``.
"""
from __future__ import annotations

from pathlib import Path
import json
from typing import Optional

import torch
import numpy as np
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import models, transforms

from .config import (DEEPFASHION_ANNOTATIONS_DIR, DEEPFASHION_DIR, DEEPFASHION_PARTITION_FILE,
                     DEEPFASHION_PATH_OVERRIDES)


IMAGE_SIZE = 224


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing DeepFashion annotation file: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]


def _table(path: Path):
    """Open an official count/header/data text table without loading it whole."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing DeepFashion annotation file: {path}")
    handle = path.open("r", encoding="utf-8-sig", errors="strict")
    try:
        count = int(handle.readline().strip())
        header = handle.readline().strip()
    except Exception:
        handle.close()
        raise ValueError(f"Malformed count/header in {path}") from None
    return count, header, handle


def read_name_list(path: Path, count_header: bool = True) -> list[str]:
    if not count_header:
        return [line.split()[0] for line in _read_lines(path)]
    count, _, handle = _table(Path(path))
    try:
        names = []
        for line in handle:
            fields = line.split()
            if fields:
                # Attribute names may contain spaces; their final column is the type.
                names.append(" ".join(fields[:-1]) if "attr_cloth" in Path(path).name else fields[0])
    finally:
        handle.close()
    if len(names) != count:
        raise ValueError(f"{path.name} declares {count} names, parsed {len(names)}")
    return names


def annotation_metadata(annotation_dir: Path = DEEPFASHION_ANNOTATIONS_DIR) -> tuple[list[str], list[str]]:
    categories = read_name_list(annotation_dir / "list_category_cloth.txt")
    attributes = read_name_list(annotation_dir / "list_attr_cloth.txt")
    return categories, attributes


class DeepFashionIndex:
    """Validated in-memory index for the official full coarse benchmark files."""
    def __init__(self, image_root: Path = DEEPFASHION_DIR,
                 annotation_dir: Path = DEEPFASHION_ANNOTATIONS_DIR,
                 partition_file: Path = DEEPFASHION_PARTITION_FILE,
                 path_overrides_file: Path = DEEPFASHION_PATH_OVERRIDES,
                 verify_images: bool = True):
        self.image_root = Path(image_root)
        self.annotation_dir = Path(annotation_dir)
        self.partition_file = Path(partition_file)
        self.path_overrides = (json.loads(Path(path_overrides_file).read_text(encoding="utf-8"))
                               if Path(path_overrides_file).is_file() else {})
        self.category_names, self.attribute_names = annotation_metadata(self.annotation_dir)
        if len(set(self.category_names)) != len(self.category_names):
            raise ValueError("Duplicate category names in list_category_cloth.txt")
        if len(set(self.attribute_names)) != len(self.attribute_names):
            raise ValueError("Duplicate full attribute names in list_attr_cloth.txt")
        self.category_count, self.attribute_count = len(self.category_names), len(self.attribute_names)
        if self.category_count != 50 or self.attribute_count != 1000:
            raise ValueError(f"Expected official coarse dimensions 50/1000; got {self.category_count}/{self.attribute_count}")

        declared, _, handle = _table(self.partition_file)
        self.paths, self.split_codes = [], []
        split_ids = {"train": 0, "val": 1, "test": 2}
        try:
            for line_number, line in enumerate(handle, start=3):
                fields = line.split()
                if len(fields) != 2 or fields[1] not in split_ids:
                    raise ValueError(f"Malformed partition row {line_number}: {line.rstrip()!r}")
                self.paths.append(fields[0])
                self.split_codes.append(split_ids[fields[1]])
        finally:
            handle.close()
        if len(self.paths) != declared or len(set(self.paths)) != declared:
            raise ValueError(f"Partition declares {declared} rows but has {len(self.paths)} rows or duplicate paths")
        self.split_codes = np.asarray(self.split_codes, dtype=np.uint8)
        self.path_to_row = {path: i for i, path in enumerate(self.paths)}
        n = len(self.paths)
        self.category_ids = np.full(n, -1, dtype=np.int16)
        self.boxes = np.full((n, 4), -1, dtype=np.int16)
        self.attributes = np.zeros((n, self.attribute_count), dtype=np.int8)

        self._load_category_rows(n)
        self._load_bbox_rows(n)
        self._load_attribute_rows(n)
        if np.any(self.category_ids < 0):
            raise ValueError("Some partition rows are missing category annotations")
        if np.any(self.boxes < 0):
            raise ValueError("Some partition rows are missing or have negative bounding boxes")
        if verify_images:
            missing = next((self.image_path_for(path) for path in self.paths if not self.image_path_for(path).is_file()), None)
            if missing is not None:
                raise FileNotFoundError(f"Partition image is missing: {missing}")

    def image_path_for(self, original_path: str) -> Path:
        return self.image_root / self.path_overrides.get(original_path, original_path)

    def _load_category_rows(self, expected):
        path = self.annotation_dir / "list_category_img.txt"
        count, _, handle = _table(path)
        seen = np.zeros(expected, dtype=np.bool_)
        try:
            for row, line in enumerate(handle, start=1):
                fields = line.split()
                if len(fields) != 2:
                    raise ValueError(f"Malformed category row {row} in {path.name}")
                index = self.path_to_row.get(fields[0])
                label = int(fields[1]) - 1
                if index is None or seen[index]:
                    raise ValueError(f"Unknown/duplicate category image path {fields[0]}")
                if label < 0 or label >= self.category_count:
                    raise ValueError(f"Category ID out of range for {fields[0]}: {label + 1}")
                self.category_ids[index] = label
                seen[index] = True
        finally:
            handle.close()
        if row != count or count != expected or not seen.all():
            raise ValueError(f"Category annotations are not fully aligned: declared={count}, rows={row}, expected={expected}")

    def _load_bbox_rows(self, expected):
        path = self.annotation_dir / "list_bbox.txt"
        count, _, handle = _table(path)
        seen = np.zeros(expected, dtype=np.bool_)
        try:
            for row, line in enumerate(handle, start=1):
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(f"Malformed bbox row {row} in {path.name}")
                index = self.path_to_row.get(fields[0])
                box = [int(value) for value in fields[1:]]
                if index is None or seen[index]:
                    raise ValueError(f"Unknown/duplicate bbox image path {fields[0]}")
                x1, y1, x2, y2 = box
                if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                    raise ValueError(f"Invalid bbox for {fields[0]}: {box}")
                self.boxes[index] = box
                seen[index] = True
        finally:
            handle.close()
        if row != count or count != expected or not seen.all():
            raise ValueError(f"Bounding boxes are not fully aligned: declared={count}, rows={row}, expected={expected}")

    def _load_attribute_rows(self, expected):
        path = self.annotation_dir / "list_attr_img.txt"
        count, _, handle = _table(path)
        seen = np.zeros(expected, dtype=np.bool_)
        try:
            for row, line in enumerate(handle, start=1):
                fields = line.split(maxsplit=1)
                if len(fields) != 2:
                    raise ValueError(f"Malformed attribute row {row} in {path.name}")
                index = self.path_to_row.get(fields[0])
                if index is None or seen[index]:
                    raise ValueError(f"Unknown/duplicate attribute image path {fields[0]}")
                labels = np.fromstring(fields[1], sep=" ", dtype=np.int8)
                if labels.size != self.attribute_count:
                    raise ValueError(f"Attribute row {row} has {labels.size} labels; expected {self.attribute_count}")
                if np.any((labels < -1) | (labels > 1)):
                    raise ValueError(f"Attribute row {row} contains labels outside -1/0/1")
                self.attributes[index] = labels
                seen[index] = True
                if row % 50000 == 0:
                    print(f"Validated {row}/{count} attribute rows", flush=True)
        finally:
            handle.close()
        if row != count or count != expected or not seen.all():
            raise ValueError(f"Attribute annotations are not fully aligned: declared={count}, rows={row}, expected={expected}")


class DeepFashionDataset(Dataset):
    """Split view over the official full-image lists and evaluation partition.

    Official attribute labels are 1 (positive), -1 (negative), and 0 (unknown).
    Unknown targets are masked from BCE; negatives map to target 0.
    """
    def __init__(self, split: str, image_root: Path = DEEPFASHION_DIR,
                 annotation_dir: Path = DEEPFASHION_ANNOTATIONS_DIR,
                 image_size: int = IMAGE_SIZE, require_images: bool = True,
                 annotation_index: Optional[DeepFashionIndex] = None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        self.index = annotation_index or DeepFashionIndex(
            image_root=image_root, annotation_dir=annotation_dir, verify_images=require_images)
        self.split_id = {"train": 0, "val": 1, "test": 2}[split]
        self.indices = np.flatnonzero(self.index.split_codes == self.split_id)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    @property
    def category_names(self): return self.index.category_names

    @property
    def attribute_names(self): return self.index.attribute_names

    @property
    def category_count(self): return self.index.category_count

    @property
    def attribute_count(self): return self.index.attribute_count

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = int(self.indices[item])
        path = self.index.image_path_for(self.index.paths[row])
        with Image.open(path) as source:
            image = source.convert("RGB")
        x1, y1, x2, y2 = map(int, self.index.boxes[row])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.width, x2 + 1), min(image.height, y2 + 1)
        if x2 > x1 and y2 > y1:
            image = image.crop((x1, y1, x2, y2))
        encoded = self.index.attributes[row]
        attribute_mask = torch.from_numpy(encoded != 0)
        attribute_targets = torch.from_numpy((encoded == 1).astype(np.float32))
        return (self.transform(image), torch.tensor(int(self.index.category_ids[row]), dtype=torch.long),
                attribute_targets, attribute_mask)


class MultiTaskMLP(nn.Module):
    def __init__(self, category_count: int, attribute_count: int, image_size: int = IMAGE_SIZE):
        super().__init__()
        # Fixed low-resolution pooling keeps a fully connected baseline practical
        # on a 6 GB consumer GPU while retaining the whole image as input.
        self.encoder = nn.Sequential(nn.AdaptiveAvgPool2d((16, 16)), nn.Flatten(),
                                     nn.Linear(3 * 16 * 16, 512), nn.ReLU(),
                                     nn.Dropout(.35), nn.Linear(512, 256), nn.ReLU())
        self.category_head = nn.Linear(256, category_count)
        self.attribute_head = nn.Linear(256, attribute_count)

    def forward(self, x):
        features = self.encoder(x)
        return self.category_head(features), self.attribute_head(features)


class MultiTaskCNN(nn.Module):
    def __init__(self, category_count: int, attribute_count: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(.3),
        )
        self.category_head = nn.Linear(128, category_count)
        self.attribute_head = nn.Linear(128, attribute_count)

    def forward(self, x):
        features = self.encoder(x)
        return self.category_head(features), self.attribute_head(features)


class MultiTaskResNet18(nn.Module):
    def __init__(self, category_count: int, attribute_count: int):
        super().__init__()
        backbone = models.resnet18(weights=None)
        width = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.category_head = nn.Linear(width, category_count)
        self.attribute_head = nn.Linear(width, attribute_count)

    def forward(self, x):
        features = self.encoder(x)
        return self.category_head(features), self.attribute_head(features)


def build_deepfashion_model(name: str, category_count: int, attribute_count: int):
    constructors = {"mlp": MultiTaskMLP, "cnn": MultiTaskCNN, "resnet18": MultiTaskResNet18}
    key = name.lower()
    if key not in constructors:
        raise ValueError(f"Unknown DeepFashion architecture {name!r}; choose from {', '.join(constructors)}")
    return constructors[key](category_count, attribute_count)


def multitask_loss(category_logits, attribute_logits, categories, attributes, attribute_mask):
    category_loss = nn.functional.cross_entropy(category_logits, categories)
    element_loss = nn.functional.binary_cross_entropy_with_logits(attribute_logits, attributes, reduction="none")
    mask = attribute_mask.to(element_loss.dtype)
    attribute_loss = (element_loss * mask).sum() / mask.sum().clamp_min(1)
    return category_loss + attribute_loss, category_loss.detach(), attribute_loss.detach()

