"""Input validation and post-hoc, validation-calibrated OOD scoring.

Softmax confidence is only a heuristic. A diagonal class-conditional distance
in the existing model's penultimate feature space adds a second rejection
signal without changing any learned weights.
"""
from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import CLASS_NAMES, METRICS_DIR

CALIBRATION_PATH = METRICS_DIR / "ood_validation_calibration.json"


def open_image(source) -> Image.Image:
    """Decode an uploaded image safely and return a detached PIL image."""
    def checked_copy(opened):
        width, height = opened.size
        if width > 12000 or height > 12000 or width * height > 40_000_000:
            raise ValueError("The image dimensions are too large to process safely.")
        if getattr(opened, "n_frames", 1) != 1:
            raise ValueError("Please upload a still image, not an animation.")
        image = ImageOps.exif_transpose(opened).copy()
        image.load()
        return image

    try:
        if isinstance(source, Image.Image):
            return checked_copy(source)
        with Image.open(source) as opened:
            return checked_copy(opened)
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc
    return image


def validate_image(image: Image.Image) -> tuple[bool, str | None]:
    """Check dimensions, blankness, and a minimal foreground-object signal."""
    if not isinstance(image, Image.Image):
        return False, "The uploaded file could not be decoded as an image."
    if getattr(image, "n_frames", 1) != 1:
        return False, "Please upload a still image, not an animation."
    width, height = image.size
    if width < 16 or height < 16:
        return False, "The image is too small; upload an image at least 16 × 16 pixels."
    if width > 12000 or height > 12000 or width * height > 40_000_000:
        return False, "The image dimensions are too large to process safely."
    ratio = width / height
    if ratio < 0.20 or ratio > 5.0:
        return False, "The image is unusually narrow or wide; upload a single-item image."

    gray = np.asarray(ImageOps.grayscale(image), dtype=np.float32)
    if float(gray.std()) < 4.0 or float(gray.max() - gray.min()) < 12.0:
        return False, "The image is blank or has too little visual detail."

    # Estimate a simple background from the border. This detects nearly empty
    # images without assuming that the background must be black or white.
    border = np.concatenate((gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    deviation = np.abs(gray - background)
    border_mad = float(np.median(np.abs(border - background)))
    foreground = deviation > max(12.0, 3.0 * border_mad)
    foreground_ratio = float(foreground.mean())
    if foreground_ratio < 0.003:
        return False, "No reasonably sized foreground object was found."
    if foreground_ratio > 0.995:
        return False, "The image has no clear background or foreground object."
    rows, cols = np.where(foreground)
    if rows.size == 0 or (rows.max() - rows.min() + 1) * (cols.max() - cols.min() + 1) < 0.01 * width * height:
        return False, "No reasonably sized foreground object was found."
    return True, None


def penultimate_features(model, images: torch.Tensor, model_name: str) -> torch.Tensor:
    """Return existing model activations immediately before its class logits."""
    key = model_name.lower()
    if key == "mlp":
        return model.net[:6](images)
    if key == "cnn":
        x = model.features(images).flatten(1)
        return model.classifier[1:4](x)
    raise ValueError("model_name must be 'mlp' or 'cnn'.")


def load_calibration(path: str | Path = CALIBRATION_PATH) -> dict:
    """Load additive OOD calibration data without modifying existing metrics."""
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def feature_distance(features: torch.Tensor, predicted_ids: torch.Tensor, calibration: dict) -> torch.Tensor:
    """Compute class-conditional standardized RMS distance per image."""
    means = torch.as_tensor(calibration["class_means"], device=features.device, dtype=features.dtype)
    scales = torch.as_tensor(calibration["class_scales"], device=features.device, dtype=features.dtype)
    selected_mean = means[predicted_ids]
    selected_scale = scales[predicted_ids].clamp_min(1e-4)
    return (((features - selected_mean) / selected_scale).square().mean(dim=1)).sqrt()


def reject_reasons(confidence: float, predicted_id: int, distance: float, calibration: dict, threshold: float) -> list[str]:
    reasons = []
    if confidence < threshold:
        reasons.append("low softmax confidence")
    class_limit = calibration["class_distance_limits"][predicted_id]
    if distance > class_limit:
        reasons.append("outside the validation feature range")
    return reasons


def get_model_threshold(model_name: str, calibration: dict | None = None) -> float:
    calibration = calibration or load_calibration()
    try:
        return float(calibration["models"][model_name.lower()]["confidence_threshold"])
    except (KeyError, TypeError, ValueError):
        return 0.5
