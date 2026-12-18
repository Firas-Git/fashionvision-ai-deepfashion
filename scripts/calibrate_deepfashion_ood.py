"""Calibrate DeepFashion upload OOD limits using only a held-out validation split."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms

from src.config import (DEEPFASHION_ANNOTATIONS_DIR, DEEPFASHION_CHECKPOINT_DIR,
                        DEEPFASHION_DIR, DEEPFASHION_PATH_OVERRIDES,
                        DEEPFASHION_PARTITION_FILE, DEEPFASHION_RESULTS_DIR)
from src.deepfashion import DeepFashionIndex, build_deepfashion_model
from src.deepfashion_ood import score_deepfashion_batch


class FullImageValidationDataset(Dataset):
    """Use full RGB images to match app uploads; never applies annotation boxes."""
    def __init__(self, index: DeepFashionIndex, indices: np.ndarray):
        self.index = index
        self.indices = indices
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = int(self.indices[item])
        path = self.index.image_path_for(self.index.paths[row])
        with Image.open(path) as source:
            image = source.convert("RGB")
        return self.transform(image), int(self.index.category_ids[row])


def class_statistics(features: np.ndarray, labels: np.ndarray, class_count: int,
                     minimum_count: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    global_mean = features.mean(axis=0)
    global_var = np.maximum(features.var(axis=0), 1e-8)
    means = np.repeat(global_mean[None, :], class_count, axis=0)
    scales = np.repeat(np.sqrt(global_var)[None, :], class_count, axis=0)
    counts = []
    for class_id in range(class_count):
        rows = features[labels == class_id]
        count = len(rows)
        counts.append(count)
        if count < minimum_count:
            continue
        shrink = count / (count + 50.0)
        class_mean = rows.mean(axis=0)
        class_var = np.maximum(rows.var(axis=0), global_var * .01)
        means[class_id] = shrink * class_mean + (1.0 - shrink) * global_mean
        scales[class_id] = np.sqrt(shrink * class_var + (1.0 - shrink) * global_var)
    return means, np.maximum(scales, 1e-5), counts


def quantile_limits(scores: np.ndarray, class_ids: np.ndarray, class_count: int,
                    minimum_count: int) -> tuple[list[float], list[float], list[int]]:
    global_warn = float(np.quantile(scores, .95))
    global_reject = float(np.quantile(scores, .99))
    warn, reject, counts = [], [], []
    for class_id in range(class_count):
        selected = scores[class_ids == class_id]
        counts.append(len(selected))
        if len(selected) >= minimum_count:
            warn.append(float(np.quantile(selected, .95)))
            reject.append(float(np.quantile(selected, .99)))
        else:
            warn.append(global_warn)
            reject.append(global_reject)
    return warn, reject, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEEPFASHION_RESULTS_DIR / "ood_calibration.json")
    parser.add_argument("--overwrite", action="store_true", help="Replace only the OOD calibration artifact")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers nonnegative")
    out = args.output if args.output.is_absolute() else ROOT / args.output
    if out.exists() and not args.overwrite:
        print(f"Refusing to overwrite existing calibration: {out}; pass --overwrite to replace this calibration file.")
        return 2

    checkpoint_path = DEEPFASHION_CHECKPOINT_DIR / "resnet18_best.pt"
    if not checkpoint_path.is_file():
        print(f"Missing saved ResNet18 checkpoint: {checkpoint_path}")
        return 1
    index = DeepFashionIndex(image_root=DEEPFASHION_DIR,
        annotation_dir=DEEPFASHION_ANNOTATIONS_DIR, partition_file=DEEPFASHION_PARTITION_FILE,
        path_overrides_file=DEEPFASHION_PATH_OVERRIDES, verify_images=True)
    validation_indices = np.flatnonzero(index.split_codes == 1)
    if len(validation_indices) < 100:
        print(f"Validation split is too small for calibration: {len(validation_indices)}")
        return 1

    # Disjoint halves: first half fits prototypes/scales, second half calibrates limits.
    rng = np.random.default_rng(args.seed)
    permutation = rng.permutation(validation_indices)
    middle = len(permutation) // 2
    fit_indices, calibration_indices = permutation[:middle], permutation[middle:]
    all_indices = np.concatenate((fit_indices, calibration_indices))
    dataset = FullImageValidationDataset(index, all_indices)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    categories = checkpoint["category_names"]
    if categories != index.category_names:
        print("Checkpoint category map does not match local validation annotations.")
        return 1
    model = build_deepfashion_model("resnet18", len(categories), len(checkpoint["attribute_names"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    feature_parts, logit_parts, label_parts = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            features = model.encoder(images)
            category_logits = model.category_head(features)
            feature_parts.append(features.float().cpu().numpy())
            logit_parts.append(category_logits.float().cpu().numpy())
            label_parts.append(labels.numpy())
    features = np.concatenate(feature_parts)
    logits = np.concatenate(logit_parts)
    labels = np.concatenate(label_parts)
    fit_features, cal_features = features[:middle], features[middle:]
    fit_labels, cal_labels = labels[:middle], labels[middle:]

    min_fit = 20
    means, scales, fit_counts = class_statistics(fit_features, fit_labels, len(categories), min_fit)
    logits_t = torch.from_numpy(logits[middle:])
    features_t = torch.from_numpy(cal_features)
    prototype_cal = {"class_means": means.tolist(), "class_scales": scales.tolist()}
    scored = score_deepfashion_batch(logits_t, features_t, prototype_cal)
    conf = scored["confidence"].numpy()
    entropy = scored["entropy"].numpy()
    sorted_probs = scored["probabilities"].sort(dim=1, descending=True).values.numpy()
    margin = sorted_probs[:, 0] - sorted_probs[:, 1]
    predicted = scored["predicted"].numpy()
    distances = scored["feature_distance"].numpy()
    dist_warn, dist_reject, pred_counts = quantile_limits(distances, predicted, len(categories), 20)
    conf_reject = float(np.quantile(conf, .01))
    conf_warn = float(np.quantile(conf, .05))
    ent_warn = float(np.quantile(entropy, .95))
    ent_reject = float(np.quantile(entropy, .99))
    # Acceptance uses stricter central validation coverage cutoffs. Borderline
    # uploads are warnings with no class/attribute output.
    conf_accept = float(np.quantile(conf, .60))
    margin_accept = float(np.quantile(margin, .10))
    entropy_accept = float(np.quantile(entropy, .90))
    # A p90 class-conditional distance cutoff is calibrated below separately.
    dist_accept = []
    for class_id in range(len(categories)):
        selected = distances[predicted == class_id]
        dist_accept.append(float(np.quantile(selected, .90)) if len(selected) >= 20
                           else float(np.quantile(distances, .90)))
    result = {
        "version": 1,
        "method": "resnet18_validation_diagonal_mahalanobis_v1",
        "model": "resnet18",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "category_names": categories,
        "feature_description": "512-dimensional output of the saved ResNet18 encoder; full-image preprocessing matches Streamlit uploads",
        "calibration_source": "official validation partition only; disjoint deterministic halves",
        "validation_split_seed": int(args.seed),
        "fit_images": int(len(fit_indices)),
        "threshold_calibration_images": int(len(calibration_indices)),
        "fit_image_preprocessing": "RGB full image resize 224x224; ImageNet mean/std; no bbox crop",
        "minimum_class_fit_count": min_fit,
        "class_fit_counts": fit_counts,
        "class_threshold_prediction_counts": pred_counts,
        "class_means": means.tolist(),
        "class_scales": scales.tolist(),
        "thresholds": {
            "confidence_reject_below": conf_reject,
            "confidence_warn_below": conf_warn,
            "entropy_warn_above": ent_warn,
            "entropy_reject_above": ent_reject,
            "confidence_accept_at_least": conf_accept,
            "margin_accept_at_least": margin_accept,
            "entropy_accept_at_most": entropy_accept,
            "class_distance_accept_at_most": dist_accept,
            "class_distance_warn_above": dist_warn,
            "class_distance_reject_above": dist_reject,
            "quantiles": {"confidence_reject": .01, "confidence_warning": .05,
                          "entropy_warning": .95, "entropy_reject": .99,
                          "class_distance_warning": .95, "class_distance_reject": .99,
                          "confidence_accept": .60, "margin_accept": .10,
                          "entropy_accept": .90, "class_distance_accept": .90},
        },
        "validation_calibration_summary": {
            "calibration_confidence_p01": conf_reject,
            "calibration_confidence_p05": conf_warn,
            "calibration_entropy_p95": ent_warn,
            "calibration_entropy_p99": ent_reject,
            "calibration_feature_distance_p95": float(np.quantile(distances, .95)),
            "calibration_feature_distance_p99": float(np.quantile(distances, .99)),
        },
        "limitations": "Thresholds describe held-out validation behavior only. OOD detection is heuristic and cannot guarantee rejection of every unrelated image.",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote validation-only calibration: {out}")
    print(f"Fit/calibration images: {len(fit_indices):,}/{len(calibration_indices):,}; device={device}")
    print(f"Confidence reject/warn: {conf_reject:.4f}/{conf_warn:.4f}")
    print(f"Entropy warn/reject: {ent_warn:.4f}/{ent_reject:.4f}")
    print(f"Feature distance p95/p99: {np.quantile(distances,.95):.4f}/{np.quantile(distances,.99):.4f}")
    print(f"Display thresholds: confidence p60={conf_accept:.4f}, margin p10={margin_accept:.4f}, entropy p90={entropy_accept:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
