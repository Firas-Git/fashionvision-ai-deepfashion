"""Conservative, validation-calibrated OOD screening for DeepFashion uploads.

This wrapper does not change model weights. It combines ResNet18 category
confidence/entropy with class-conditional distance in its existing 512-D
encoder representation and basic image-quality checks.
"""
from __future__ import annotations

from pathlib import Path
import json
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from .config import DEEPFASHION_RESULTS_DIR

CALIBRATION_PATH = DEEPFASHION_RESULTS_DIR / "ood_calibration.json"


def load_deepfashion_calibration(path: str | Path = CALIBRATION_PATH) -> dict:
    path = Path(path)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def validate_deepfashion_image(image: Image.Image) -> tuple[str, str | None]:
    """Return ('ok'|'warning'|'rejected', reason) for basic image validity."""
    if not isinstance(image, Image.Image):
        return "rejected", "The upload could not be decoded as an image."
    if getattr(image, "n_frames", 1) != 1:
        return "rejected", "Please upload a still image, not an animation."
    width, height = image.size
    if width < 64 or height < 64:
        return "rejected", "The image is too small; upload a clear image at least 64 × 64 pixels."
    if width > 12000 or height > 12000 or width * height > 40_000_000:
        return "rejected", "The image dimensions are too large to process safely."
    aspect = width / height
    if aspect < 0.18 or aspect > 5.5:
        return "rejected", "The image is unusually narrow or wide. Upload a clear clothing image."
    gray = np.asarray(ImageOps.grayscale(image), dtype=np.float32)
    spread = float(gray.std())
    if spread < 2.0 or float(gray.max() - gray.min()) < 8.0:
        return "rejected", "The image is blank or has too little visual detail."
    if spread < 7.0:
        return "warning", "The image has low contrast, so its clothing prediction may be unreliable."
    return "ok", None


def penultimate_features(model, images: torch.Tensor) -> torch.Tensor:
    """Return the trained ResNet18 encoder features before both task heads."""
    return model.encoder(images)


def _entropy(probabilities: torch.Tensor) -> torch.Tensor:
    p = probabilities.clamp_min(1e-12)
    return -(p * p.log()).sum(dim=1) / np.log(probabilities.shape[1])


def score_deepfashion_batch(category_logits: torch.Tensor, features: torch.Tensor,
                            calibration: dict) -> dict[str, torch.Tensor]:
    """Compute confidence, normalized entropy, and predicted-class feature distance."""
    probabilities = category_logits.softmax(dim=1)
    confidence, predicted = probabilities.max(dim=1)
    entropy = _entropy(probabilities)
    means = torch.as_tensor(calibration["class_means"], device=features.device, dtype=features.dtype)
    scales = torch.as_tensor(calibration["class_scales"], device=features.device, dtype=features.dtype).clamp_min(1e-6)
    selected_mean = means[predicted]
    selected_scale = scales[predicted]
    distance = (((features - selected_mean) / selected_scale).square().mean(dim=1)).sqrt()
    return {"probabilities": probabilities, "confidence": confidence, "predicted": predicted,
            "entropy": entropy, "feature_distance": distance}


def assess_deepfashion_output(image: Image.Image, category_logits: torch.Tensor,
                              features: torch.Tensor, calibration: dict) -> dict[str, Any]:
    """Conservative 3-state screen. Warning/rejected results must not show labels."""
    quality, reason = validate_deepfashion_image(image)
    if quality == "rejected":
        return {"status": "rejected", "reasons": [reason], "scores": {}}
    if not calibration or calibration.get("method") != "resnet18_validation_diagonal_mahalanobis_v1":
        return {"status": "warning", "reasons": ["Validation-based OOD calibration is unavailable."], "scores": {}}
    scores = score_deepfashion_batch(category_logits, features, calibration)
    predicted = int(scores["predicted"][0].item())
    confidence = float(scores["confidence"][0].item())
    entropy = float(scores["entropy"][0].item())
    distance = float(scores["feature_distance"][0].item())
    sorted_probs = scores["probabilities"].sort(dim=1, descending=True).values[0]
    margin = float((sorted_probs[0] - sorted_probs[1]).item())
    counts = calibration.get("class_fit_counts", [])
    min_count = int(calibration.get("minimum_class_fit_count", 20))
    unsupported_class = predicted >= len(counts) or counts[predicted] < min_count
    reasons = []
    if reason:
        reasons.append(reason)
    if unsupported_class:
        reasons.append("The predicted category has too little validation support for reliable screening.")

    cut = calibration["thresholds"]
    rejected = []
    warning = []
    if confidence < cut["confidence_reject_below"]:
        rejected.append("category confidence is outside the validation range")
    elif confidence < cut["confidence_warn_below"]:
        warning.append("category confidence is unusually low")
    if entropy > cut["entropy_reject_above"]:
        rejected.append("category probabilities are unusually uncertain")
    elif entropy > cut["entropy_warn_above"]:
        warning.append("category probabilities are uncertain")
    limit = cut["class_distance_reject_above"][predicted]
    warn_limit = cut["class_distance_warn_above"][predicted]
    if distance > limit:
        rejected.append("ResNet18 features are outside the validation clothing-image range")
    elif distance > warn_limit:
        warning.append("ResNet18 features are atypical for the predicted category")

    # Passing loose tail checks is insufficient to show a label. Require the
    # prediction to also lie in a conservative central region of validation.
    # Any borderline case is surfaced as ambiguous and receives no prediction.
    if confidence < cut["confidence_accept_at_least"]:
        warning.append("category confidence is below the conservative display range")
    if margin < cut["margin_accept_at_least"]:
        warning.append("top category scores are too close to distinguish")
    if entropy > cut["entropy_accept_at_most"]:
        warning.append("category distribution is less decisive than the display range")
    if distance > cut["class_distance_accept_at_most"][predicted]:
        warning.append("features are outside the central validation range for the predicted category")

    if rejected:
        status = "rejected"
    elif warning or unsupported_class or quality == "warning":
        status = "warning"
    else:
        status = "accepted"
    reasons.extend(rejected or warning)
    return {"status": status, "reasons": reasons,
            "scores": {"confidence": confidence, "normalized_entropy": entropy,
                       "top_two_margin": margin, "feature_distance": distance,
                       "predicted_id": predicted}}
