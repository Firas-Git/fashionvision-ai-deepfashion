"""Calibrate post-hoc rejection limits on the existing validation split.

This script does not train models or write existing model/test metrics. It
creates `results/metrics/ood_validation_calibration.json` only.
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import CLASS_NAMES, DEVICE, METRICS_DIR
from src.dataset import make_loaders
from src.evaluate import load_checkpoint
from src.models import CNN, MLP
from src.ood import penultimate_features


def main():
    _, validation_loader, _ = make_loaders(download=False)
    calibration = {
        "method": "5th-percentile max-softmax threshold plus class-conditional diagonal feature-distance threshold",
        "data": "Seeded 6,000-example validation split from official Fashion-MNIST training partition",
        "softmax_target_validation_rejection_rate": 0.05,
        "feature_distance_target_class_tail": 0.05,
        "models": {},
    }
    for model_name, constructor in (("cnn", CNN), ("mlp", MLP)):
        checkpoint = Path("models") / f"{model_name}_best.pt"
        model = load_checkpoint(constructor(), checkpoint, DEVICE).to(DEVICE).eval()
        confidences, labels, predictions, features = [], [], [], []
        with torch.inference_mode():
            for images, target in validation_loader:
                images = images.to(DEVICE)
                logits = model(images)
                probabilities = logits.softmax(dim=1)
                batch_features = penultimate_features(model, images, model_name)
                confidence, predicted = probabilities.max(dim=1)
                confidences.extend(confidence.cpu().numpy().tolist())
                labels.extend(target.numpy().tolist())
                predictions.extend(predicted.cpu().numpy().tolist())
                features.extend(batch_features.cpu().numpy().tolist())

        conf = np.asarray(confidences, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        pred = np.asarray(predictions, dtype=np.int64)
        feats = np.asarray(features, dtype=np.float64)
        confidence_threshold = float(np.quantile(conf, 0.05))
        means, scales, limits, true_label_distances = [], [], [], np.full(len(y), np.nan)
        for class_id in range(len(CLASS_NAMES)):
            class_features = feats[y == class_id]
            mean = class_features.mean(axis=0)
            scale = np.maximum(class_features.std(axis=0), 0.05)
            distances = np.sqrt(np.mean(((class_features - mean) / scale) ** 2, axis=1))
            limit = float(np.quantile(distances, 0.95))
            means.append(mean.tolist())
            scales.append(scale.tolist())
            limits.append(limit)
            true_label_distances[y == class_id] = distances

        predicted_distances = np.empty(len(y), dtype=np.float64)
        for class_id in range(len(CLASS_NAMES)):
            select = pred == class_id
            if not np.any(select):
                continue
            predicted_distances[select] = np.sqrt(np.mean(((feats[select] - means[class_id]) / scales[class_id]) ** 2, axis=1))
        accepted = (conf >= confidence_threshold) & (predicted_distances <= np.asarray(limits)[pred])
        accepted_count = int(accepted.sum())
        model_calibration = {
            "confidence_threshold": confidence_threshold,
            "validation_samples": len(y),
            "validation_accuracy": float((pred == y).mean()),
            "validation_acceptance_rate": float(accepted.mean()),
            "validation_rejection_rate": float(1.0 - accepted.mean()),
            "accepted_validation_accuracy": float((pred[accepted] == y[accepted]).mean()) if accepted_count else None,
            "class_means": means,
            "class_scales": scales,
            "class_distance_limits": limits,
            "confidence_validation_quantiles": {str(q): float(np.quantile(conf, q)) for q in (0.01, 0.05, 0.10, 0.25, 0.50)},
            "feature_distance_validation_quantiles": {str(q): float(np.quantile(true_label_distances, q)) for q in (0.50, 0.90, 0.95, 0.99)},
        }
        calibration["models"][model_name] = model_calibration
        print(f"{model_name.upper()}: confidence threshold={confidence_threshold:.4f}, validation accepted={accepted.mean():.1%}, accepted accuracy={model_calibration['accepted_validation_accuracy']:.1%}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    output = METRICS_DIR / "ood_validation_calibration.json"
    output.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    print(f"Wrote additive calibration file: {output}")


if __name__ == "__main__":
    main()
