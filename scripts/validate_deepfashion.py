"""Validate the locally prepared DeepFashion coarse benchmark without downloading it."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (DEEPFASHION_ANNOTATIONS_DIR, DEEPFASHION_DIR,
                        DEEPFASHION_PARTITION_FILE, DEEPFASHION_PATH_OVERRIDES)
from src.deepfashion import DeepFashionIndex


def main() -> int:
    required = {
        "image directory": DEEPFASHION_DIR / "img",
        "annotation directory": DEEPFASHION_ANNOTATIONS_DIR,
        "partition file": DEEPFASHION_PARTITION_FILE,
        "Windows path override map": DEEPFASHION_PATH_OVERRIDES,
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        print("FAIL: DeepFashion is not prepared locally:")
        for item in missing:
            print(f"  - {item}")
        print("See data/README.md. This validator does not download or extract files.")
        return 1

    try:
        index = DeepFashionIndex(
            image_root=DEEPFASHION_DIR,
            annotation_dir=DEEPFASHION_ANNOTATIONS_DIR,
            partition_file=DEEPFASHION_PARTITION_FILE,
            path_overrides_file=DEEPFASHION_PATH_OVERRIDES,
            verify_images=True,
        )
    except Exception as exc:
        print(f"FAIL: DeepFashion validation failed: {type(exc).__name__}: {exc}")
        return 1

    counts = {name: int((index.split_codes == code).sum())
              for name, code in (("train", 0), ("val", 1), ("test", 2))}
    expected_counts = {"train": 209_222, "val": 40_000, "test": 40_000}
    if len(index.paths) != 289_222 or counts != expected_counts:
        print(f"FAIL: unexpected partition dimensions: rows={len(index.paths):,}, splits={counts}")
        return 1
    unknown = int((index.attributes == 0).sum())
    print("PASS: local DeepFashion Category and Attribute Prediction files are aligned.")
    print(f"  Partition images: {len(index.paths):,}")
    print(f"  Splits: train={counts['train']:,}, val={counts['val']:,}, test={counts['test']:,}")
    print(f"  Categories: {index.category_count}; attributes: {index.attribute_count}")
    print(f"  Unknown attribute entries: {unknown:,} (masked by the training/evaluation code)")
    print(f"  Bounding boxes: {len(index.boxes):,}; image paths resolved: {len(index.paths):,}")
    print(f"  Windows path overrides: {len(index.path_overrides):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
