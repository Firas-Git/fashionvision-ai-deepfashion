"""DeepFashion upload-screening tests.

Synthetic controls and the three unrelated fixture photos are smoke tests only;
they are not an OOD benchmark and are never used to set calibration cutoffs.
"""
from __future__ import annotations

from pathlib import Path
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from src.config import DEEPFASHION_CHECKPOINT_DIR, DEEPFASHION_ANNOTATIONS_DIR
from src.deepfashion import DeepFashionIndex, build_deepfashion_model
from src.deepfashion_ood import (assess_deepfashion_output,
                                 load_deepfashion_calibration,
                                 penultimate_features, validate_deepfashion_image)

ROOT = Path(__file__).resolve().parents[1]
OOD_FIXTURES = ROOT / "tests" / "fixtures" / "ood"
CALIBRATION = ROOT / "results" / "deepfashion" / "ood_calibration.json"
CHECKPOINT = DEEPFASHION_CHECKPOINT_DIR / "resnet18_best.pt"


def _synthetic_cases():
    doc = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(doc)
    for y in range(25, 235, 24):
        draw.text((20, y), "INVOICE 2026  ITEM 12345", fill="black")
    rng = np.random.default_rng(42)
    noise = Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8))
    blank = Image.new("RGB", (256, 256), "white")
    return {"document_text_synthetic": doc, "random_noise_synthetic": noise,
            "blank_synthetic": blank}


def test_image_quality_rejects_blank_small_and_reports_corrupt_upload():
    assert validate_deepfashion_image(Image.new("RGB", (256, 256), "white"))[0] == "rejected"
    assert validate_deepfashion_image(Image.new("RGB", (32, 32), "red"))[0] == "rejected"
    # A truncated/corrupt byte stream must fail cleanly at image decoding.
    from src.ood import open_image
    with pytest.raises(ValueError):
        open_image(b"not an image")


@pytest.fixture(scope="module")
def screen_upload():
    if not (CALIBRATION.is_file() and CHECKPOINT.is_file()):
        pytest.skip("Local DeepFashion calibration/checkpoint are unavailable")
    calibration = load_deepfashion_calibration(CALIBRATION)
    if not calibration:
        pytest.skip("Local DeepFashion calibration is unavailable")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model = build_deepfashion_model("resnet18", len(checkpoint["category_names"]),
                                    len(checkpoint["attribute_names"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    from torchvision import transforms
    preprocess = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225))])

    def run(image):
        image = image.convert("RGB")
        tensor = preprocess(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            feature = penultimate_features(model, tensor)
            logits = model.category_head(feature)
        return assess_deepfashion_output(image, logits, feature, calibration)
    return run


def test_real_validation_clothing_image_remains_classifiable(screen_upload):
    if not (DEEPFASHION_ANNOTATIONS_DIR / "list_attr_cloth.txt").is_file():
        pytest.skip("Local validation dataset is unavailable")
    index = DeepFashionIndex(verify_images=True)
    val_rows = np.flatnonzero(index.split_codes == 1)
    # A small deterministic sample finds a representative accepted in-domain
    # image without using the official test partition.
    from PIL import Image as PILImage
    accepted = False
    accepted_image = None
    for row in val_rows[:96]:
        path = index.image_path_for(index.paths[int(row)])
        with PILImage.open(path) as src:
            result = screen_upload(src.convert("RGB"))
        if result["status"] == "accepted":
            accepted = True
            accepted_image = src.convert("RGB")
            break
    assert accepted, "No sampled real validation clothing image passed the display gate"

    # Exercise the actual Streamlit route with that accepted real validation
    # image, ensuring the normal category presentation remains available.
    from streamlit.testing.v1 import AppTest
    payload = BytesIO()
    accepted_image.save(payload, format="JPEG")
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run(timeout=30)
    app.radio[0].set_value("DeepFashion").run(timeout=30)
    app.get("file_uploader")[0].set_value(
        ("validation_clothing.jpg", payload.getvalue(), "image/jpeg")).run(timeout=30)
    assert not app.exception
    assert any(metric.label == "Predicted category" for metric in app.metric)
    assert any("Highest-scoring attributes" in element.value for element in app.markdown)


def test_streamlit_suppresses_predictions_for_blank_and_corrupt_uploads():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run(timeout=30)
    assert not app.exception  # Original Fashion-MNIST default route still starts.
    app.radio[0].set_value("DeepFashion").run(timeout=30)
    blank = BytesIO()
    Image.new("RGB", (256, 256), "white").save(blank, format="PNG")
    uploader = app.get("file_uploader")[0]
    uploader.set_value(("blank.png", blank.getvalue(), "image/png")).run(timeout=30)
    assert not app.exception
    assert any("Unsupported image" in error.value for error in app.error)
    assert not app.metric
    assert not any("Highest-scoring attributes" in element.value for element in app.markdown)
    assert any(button.label == "Upload another image" for button in app.button)

    app.get("file_uploader")[0].set_value(
        ("corrupt.png", b"not an image", "image/png")).run(timeout=30)
    assert not app.exception
    assert not app.metric
    assert not any("Highest-scoring attributes" in element.value for element in app.markdown)
    assert any(button.label == "Upload another image" for button in app.button)


@pytest.mark.parametrize("name", ["car.jpg", "dog.jpg", "landscape.jpg"])
def test_unrelated_real_world_smoke_images_never_get_confident_labels(screen_upload, name):
    # These three supplied photos are illustrative smoke controls, not a
    # representative or statistically valid real-world OOD evaluation.
    with Image.open(OOD_FIXTURES / name) as image:
        result = screen_upload(image)
    assert result["status"] != "accepted", (name, result["scores"])


@pytest.mark.parametrize("name", ["document_text_synthetic", "random_noise_synthetic"])
def test_synthetic_unsupported_images_do_not_get_confident_labels(screen_upload, name):
    result = screen_upload(_synthetic_cases()[name])
    assert result["status"] != "accepted", (name, result["scores"])


def test_synthetic_blank_is_rejected_without_model_prediction(screen_upload):
    result = screen_upload(_synthetic_cases()["blank_synthetic"])
    assert result["status"] == "rejected"
    assert not result["scores"]


def test_ambiguous_distribution_warns_without_showing_category(screen_upload):
    image = Image.new("RGB", (256, 256), "#888888")
    draw = ImageDraw.Draw(image)
    draw.ellipse((50, 20, 200, 230), fill="#8a8588", outline="#868686", width=5)
    result = screen_upload(image)
    assert result["status"] != "accepted"
