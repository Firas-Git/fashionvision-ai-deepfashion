"""Diagnostics and isolated second-phase DeepFashion experiments.

All phase-2 artifacts are written beneath the `phase2` subfolders so the
three-epoch baseline checkpoints, histories, and metrics remain unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.config import (DEEPFASHION_ANNOTATIONS_DIR, DEEPFASHION_CHECKPOINT_DIR,
                        DEEPFASHION_DIR, DEEPFASHION_PARTITION_FILE,
                        DEEPFASHION_PATH_OVERRIDES, DEEPFASHION_RESULTS_DIR)
from src.deepfashion import (DeepFashionDataset, DeepFashionIndex,
                             build_deepfashion_model, multitask_loss)


PHASE2_RESULTS = DEEPFASHION_RESULTS_DIR / "phase2"
PHASE2_MODELS = DEEPFASHION_CHECKPOINT_DIR / "phase2"


def write_csv(path: Path, header: list[str], rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def attribute_counts(index: DeepFashionIndex, split_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.flatnonzero(index.split_codes == split_id)
    labels = index.attributes[rows]
    return ((labels == 1).sum(axis=0), (labels == -1).sum(axis=0), (labels == 0).sum(axis=0))


def unknown_mask_sanity_check() -> dict:
    """Prove a masked unknown target contributes neither loss nor gradient."""
    device = torch.device("cpu")
    cat = torch.tensor([[2.0, -1.0]], requires_grad=True)
    attrs = torch.tensor([[0.7, -900.0, -0.3]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, False, True]])
    loss_a, _, attr_loss_a = multitask_loss(cat, attrs, torch.tensor([0]), target, mask)
    loss_a.backward()
    grad_unknown = float(attrs.grad[0, 1])
    loss_b, _, attr_loss_b = multitask_loss(
        cat.detach(), torch.tensor([[0.7, 900.0, -0.3]]), torch.tensor([0]), target, mask)
    return {"real_dataset_unknown_entries": 0,
            "synthetic_masked_loss_invariant": bool(torch.isclose(attr_loss_a, attr_loss_b)),
            "synthetic_unknown_logit_gradient": grad_unknown,
            "synthetic_unknown_excluded": bool(grad_unknown == 0.0)}


def threshold_counts(probabilities: np.ndarray, targets: np.ndarray,
                     known: np.ndarray, threshold: float):
    pred = probabilities >= threshold
    tp = np.logical_and(np.logical_and(pred, targets), known).sum(axis=0, dtype=np.int64)
    fp = np.logical_and(np.logical_and(pred, ~targets), known).sum(axis=0, dtype=np.int64)
    fn = np.logical_and(np.logical_and(~pred, targets), known).sum(axis=0, dtype=np.int64)
    tn = np.logical_and(np.logical_and(~pred, ~targets), known).sum(axis=0, dtype=np.int64)
    return tp, fp, fn, tn


def score_threshold(tp, fp, fn):
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fn) > 0)
    f1 = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=np.float64),
                   where=(2 * tp + fp + fn) > 0)
    micro_tp, micro_fp, micro_fn = tp.sum(), fp.sum(), fn.sum()
    micro_precision = micro_tp / (micro_tp + micro_fp) if micro_tp + micro_fp else 0.0
    micro_recall = micro_tp / (micro_tp + micro_fn) if micro_tp + micro_fn else 0.0
    micro_f1 = (2 * micro_tp / (2 * micro_tp + micro_fp + micro_fn)
                if 2 * micro_tp + micro_fp + micro_fn else 0.0)
    return {"macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "micro_precision": float(micro_precision),
            "micro_recall": float(micro_recall), "micro_f1": float(micro_f1),
            "predicted_positive_count": int(tp.sum() + fp.sum())}


def find_global_attribute_threshold(probabilities: np.ndarray, targets: np.ndarray,
                                    known: np.ndarray, bins: int = 1000):
    """Find global micro/macro F1 thresholds using per-attribute histograms."""
    attribute_count = probabilities.shape[1]
    positive_hist = np.zeros((bins, attribute_count), dtype=np.int64)
    negative_hist = np.zeros_like(positive_hist)
    for column in range(attribute_count):
        bin_ids = np.minimum((probabilities[:, column] * bins).astype(np.int32), bins - 1)
        mask = known[:, column]
        positive_hist[:, column] = np.bincount(
            bin_ids[mask & targets[:, column]], minlength=bins)
        negative_hist[:, column] = np.bincount(
            bin_ids[mask & ~targets[:, column]], minlength=bins)
    tp = np.cumsum(positive_hist[::-1], axis=0, dtype=np.int64)[::-1]
    fp = np.cumsum(negative_hist[::-1], axis=0, dtype=np.int64)[::-1]
    fn_total = positive_hist.sum(axis=0, dtype=np.int64)
    candidates = np.arange(1, bins, dtype=np.int32)
    tps, fps = tp[candidates], fp[candidates]
    fns = fn_total[None, :] - tps
    denom = 2 * tps + fps + fns
    f1 = np.divide(2 * tps, denom, out=np.zeros_like(tps, dtype=np.float64), where=denom > 0)
    macro = f1.mean(axis=1)
    macro_best = np.flatnonzero(np.isclose(macro, macro.max(), rtol=0, atol=1e-12))[-1]
    micro_denom = 2 * tps.sum(axis=1) + fps.sum(axis=1) + fns.sum(axis=1)
    micro = np.divide(2 * tps.sum(axis=1), micro_denom,
                      out=np.zeros(len(candidates), dtype=np.float64), where=micro_denom > 0)
    micro_best = np.flatnonzero(np.isclose(micro, micro.max(), rtol=0, atol=1e-12))[-1]
    return {"macro_f1_threshold": float(candidates[macro_best] / bins),
            "macro_f1_on_validation": float(macro[macro_best]),
            "micro_f1_threshold": float(candidates[micro_best] / bins),
            "micro_f1_on_validation": float(micro[micro_best]),
            "threshold_grid_resolution": 1 / bins}


def metrics_at_threshold(probabilities, targets, known, threshold):
    tp, fp, fn, tn = threshold_counts(probabilities, targets, known, threshold)
    metrics = score_threshold(tp, fp, fn)
    metrics["threshold"] = float(threshold)
    return metrics, (tp, fp, fn, tn)


@torch.no_grad()
def predict_validation(checkpoint_path: Path, index: DeepFashionIndex, batch_size: int, workers: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    categories, attributes = checkpoint["category_names"], checkpoint["attribute_names"]
    model = build_deepfashion_model("resnet18", len(categories), len(attributes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = DeepFashionDataset("val", annotation_index=index)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=min(workers, 2),
                        pin_memory=(device.type == "cuda"), persistent_workers=workers > 0)
    y_true, category_logits_parts, attribute_logits_parts, attr_true, known_parts = [], [], [], [], []
    for images, category, target, known in loader:
        category_logits, attr_logits = model(images.to(device, non_blocking=True))
        y_true.append(category.numpy())
        category_logits_parts.append(category_logits.float().cpu().numpy())
        attribute_logits_parts.append(attr_logits.float().cpu().numpy())
        attr_true.append(target.numpy().astype(bool))
        known_parts.append(known.numpy().astype(bool))
    category_true = np.concatenate(y_true)
    category_logits = np.concatenate(category_logits_parts)
    attribute_logits = np.concatenate(attribute_logits_parts)
    attribute_true = np.concatenate(attr_true)
    attribute_known = np.concatenate(known_parts)
    return checkpoint, category_true, category_logits, attribute_logits, attribute_true, attribute_known


def run_diagnostics(args):
    out_dir = PHASE2_RESULTS / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = DeepFashionIndex(image_root=DEEPFASHION_DIR,
                             annotation_dir=DEEPFASHION_ANNOTATIONS_DIR,
                             partition_file=DEEPFASHION_PARTITION_FILE,
                             path_overrides_file=DEEPFASHION_PATH_OVERRIDES)
    split_names = {0: "train", 1: "val", 2: "test"}
    cat_rows = []
    split_summary = {}
    for split_id, split_name in split_names.items():
        rows = np.flatnonzero(index.split_codes == split_id)
        counts = np.bincount(index.category_ids[rows], minlength=index.category_count)
        for i, count in enumerate(counts):
            cat_rows.append([split_name, i, index.category_names[i], int(count), float(count / len(rows))])
        pos, neg, unknown = attribute_counts(index, split_id)
        split_summary[split_name] = {"images": int(len(rows)), "positive_attribute_labels": int(pos.sum()),
                                     "negative_attribute_labels": int(neg.sum()),
                                     "unknown_attribute_labels": int(unknown.sum()),
                                     "positive_rate_over_known": float(pos.sum() / max(1, pos.sum() + neg.sum()))}
        if split_name == "train":
            train_pos, train_neg, train_unknown = pos, neg, unknown
    write_csv(out_dir / "category_distribution_by_split.csv",
              ["split", "category_id_zero_based", "category_name", "count", "fraction"], cat_rows)
    attr_rows = []
    for i, name in enumerate(index.attribute_names):
        attr_rows.append([i, name, int(train_pos[i]), int(train_neg[i]), int(train_unknown[i]),
                          float(train_pos[i] / max(1, train_pos[i] + train_neg[i]))])
    attr_rows.sort(key=lambda row: (-row[2], row[0]))
    write_csv(out_dir / "attribute_frequencies_train.csv",
              ["attribute_id", "attribute_name", "positive", "negative", "unknown", "positive_rate"], attr_rows)

    mask_sanity = unknown_mask_sanity_check()
    mask_sanity["real_dataset_unknown_entries"] = int(sum(
        attribute_counts(index, i)[2].sum() for i in split_names))
    checkpoint_path = DEEPFASHION_CHECKPOINT_DIR / "resnet18_best.pt"
    checkpoint, category_true, category_logits, attr_logits, attr_true, known = predict_validation(
        checkpoint_path, index, args.batch_size, args.workers)
    category_prob = torch.softmax(torch.from_numpy(category_logits), dim=1).numpy()
    category_pred = category_logits.argmax(axis=1)
    category_names = checkpoint["category_names"]
    attr_names = checkpoint["attribute_names"]
    attr_probs = torch.from_numpy(attr_logits).sigmoid().numpy()

    precision, recall, f1, support = precision_recall_fscore_support(
        category_true, category_pred, labels=np.arange(len(category_names)), zero_division=0)
    cat_pred_rows = [[i, category_names[i], int(support[i]), float(precision[i]), float(recall[i]), float(f1[i])]
                     for i in range(len(category_names))]
    write_csv(out_dir / "resnet18_validation_per_category.csv",
              ["category_id_zero_based", "category", "support", "precision", "recall", "f1"], cat_pred_rows)
    cm = confusion_matrix(category_true, category_pred, labels=np.arange(len(category_names)))
    write_csv(out_dir / "resnet18_validation_confusion_matrix.csv",
              ["true_category"] + category_names,
              [[category_names[i]] + cm[i].astype(int).tolist() for i in range(len(category_names))])
    topk = {f"top_{k}_accuracy": float(np.any(np.argpartition(category_logits, -k, axis=1)[:, -k:] ==
                                                   category_true[:, None], axis=1).mean())
            for k in (1, 3, 5)}
    topk["top_1_accuracy"] = float(accuracy_score(category_true, category_pred))

    baseline_attr, (tp05, fp05, fn05, tn05) = metrics_at_threshold(attr_probs, attr_true, known, .5)
    threshold_search = find_global_attribute_threshold(attr_probs, attr_true, known)
    best_threshold = threshold_search["macro_f1_threshold"]
    tuned_attr, (tp, fp, fn, tn) = metrics_at_threshold(attr_probs, attr_true, known, best_threshold)
    attr_precision = np.divide(tp05, tp05 + fp05, out=np.zeros_like(tp05, dtype=float), where=(tp05 + fp05)>0)
    attr_recall = np.divide(tp05, tp05 + fn05, out=np.zeros_like(tp05, dtype=float), where=(tp05 + fn05)>0)
    attr_f1 = np.divide(2*tp05, 2*tp05 + fp05 + fn05, out=np.zeros_like(tp05, dtype=float), where=(2*tp05 + fp05 + fn05)>0)
    tune_p = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp)>0)
    tune_r = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn)>0)
    tune_f = np.divide(2*tp, 2*tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2*tp + fp + fn)>0)
    write_csv(out_dir / "resnet18_validation_per_attribute.csv",
              ["attribute_id", "attribute", "positive_support", "known_support",
               "p_at_0.5", "r_at_0.5", "f1_at_0.5", "predicted_positive_at_0.5",
               "p_at_global_macro_threshold", "r_at_global_macro_threshold", "f1_at_global_macro_threshold"],
              [[i, attr_names[i], int((attr_true[:, i] & known[:, i]).sum()), int(known[:, i].sum()),
                float(attr_precision[i]), float(attr_recall[i]), float(attr_f1[i]), int(tp05[i]+fp05[i]),
                float(tune_p[i]), float(tune_r[i]), float(tune_f[i])] for i in range(len(attr_names))])

    count_bins = 30
    probability_hist = np.histogram(attr_probs, bins=count_bins, range=(0, 1))[0]
    positive_probs = attr_probs[attr_true & known]
    negative_probs = attr_probs[(~attr_true) & known]
    prob_summary = {
        "all": {str(q): float(np.quantile(attr_probs, q)) for q in (.0, .1, .25, .5, .75, .9, .99, 1.0)},
        "positive_label": {str(q): float(np.quantile(positive_probs, q)) for q in (.0,.1,.25,.5,.75,.9,.99,1.0)},
        "negative_label": {str(q): float(np.quantile(negative_probs, q)) for q in (.0,.1,.25,.5,.75,.9,.99,1.0)},
        "histogram_bins_0_to_1": probability_hist.astype(int).tolist(),
        "threshold_0.5_predicted_positive_count": baseline_attr["predicted_positive_count"],
        "threshold_0.5_validation_metrics": baseline_attr,
        "validation_macro_f1_threshold_search": threshold_search,
        "validation_metrics_at_macro_f1_threshold": tuned_attr,
    }
    np.savez_compressed(out_dir / "resnet18_validation_predictions.npz",
                        category_true=category_true.astype(np.int16), category_logits=category_logits.astype(np.float16),
                        attribute_true=attr_true.astype(np.uint8), attribute_known=known.astype(np.uint8),
                        attribute_probabilities=attr_probs.astype(np.float16))
    baseline_history = json.loads((DEEPFASHION_RESULTS_DIR / "resnet18_training_history.json").read_text(encoding="utf-8"))
    best_row = min(baseline_history, key=lambda row: row["validation"]["loss"])
    loss_balance = {"best_epoch": best_row["epoch"],
                    "training_category_loss": best_row["train"]["category_loss"],
                    "training_attribute_loss": best_row["train"]["attribute_loss"],
                    "validation_category_loss": best_row["validation"]["category_loss"],
                    "validation_attribute_loss": best_row["validation"]["attribute_loss"],
                    "training_category_to_attribute_loss_ratio": best_row["train"]["category_loss"] / best_row["train"]["attribute_loss"],
                    "validation_category_to_attribute_loss_ratio": best_row["validation"]["category_loss"] / best_row["validation"]["attribute_loss"],
                    "current_scalar_loss_weights": {"category": 1.0, "attribute": 1.0}}
    sorted_pos = sorted(attr_rows, key=lambda row: (row[2], row[0]))
    result = {"data_splits": split_summary,
              "category_count": index.category_count, "attribute_count": index.attribute_count,
              "category_train_min_count": int(min(row[3] for row in cat_rows if row[0] == "train")),
              "category_train_max_count": int(max(row[3] for row in cat_rows if row[0] == "train")),
              "category_train_max_min_ratio": float(max(row[3] for row in cat_rows if row[0] == "train") / min(row[3] for row in cat_rows if row[0] == "train")),
              "most_frequent_attributes_train": [{"name": r[1], "positive": r[2]} for r in attr_rows[:20]],
              "least_frequent_attributes_train": [{"name": r[1], "positive": r[2]} for r in sorted_pos[:20]],
              "unknown_label_mask_check": mask_sanity,
              "validation_category_accuracy": float(accuracy_score(category_true, category_pred)),
              "validation_category_macro_f1": float(f1_score(category_true, category_pred, average="macro", zero_division=0)),
              "validation_category_weighted_f1": float(f1_score(category_true, category_pred, average="weighted", zero_division=0)),
              "validation_top_k": topk,
              "validation_attribute_probability_analysis": prob_summary,
              "loss_balance": loss_balance,
              "threshold_warning": "Softmax/sigmoid confidence is not an OOD guarantee. The threshold is chosen on validation only and may overfit sparse attributes.",
              "category_macro_f1_interpretation": "Compare category support and per-category recall in resnet18_validation_per_category.csv; accuracy is support-weighted while macro-F1 weights each of 50 categories equally."}
    (out_dir / "diagnostic_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / "resnet18_validation_attribute_probability_histogram.csv").write_text(
        "bin_left,bin_right,count\n" + "\n".join(f"{i/count_bins:.6f},{(i+1)/count_bins:.6f},{n}" for i,n in enumerate(probability_hist)) + "\n",
        encoding="utf-8")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("diagnose",))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_diagnostics(args)


if __name__ == "__main__":
    main()
