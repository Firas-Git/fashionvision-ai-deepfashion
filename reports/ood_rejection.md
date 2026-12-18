# Unknown / OOD rejection note

## Method

The upload path first validates that the file decodes as a still image, has supported dimensions and aspect ratio, has nontrivial contrast, and contains a minimal foreground region. Images passing those checks are converted to grayscale and resized using the existing inference preprocessing.

Inference uses two post-hoc signals without changing model weights:

1. A configurable maximum-softmax threshold. Its default for each model is the 5th percentile of maximum softmax scores on the seeded 6,000-image validation split.
2. A class-conditional diagonal feature-distance limit. Per-class means and scales are computed from the existing penultimate activations on validation images; the class limit is the 95th percentile of the corresponding validation distances.

An upload is shown as a clothing prediction only when both model-based checks pass. Rejected uploads show **Unsupported Image** and do not show a clothing class or class-probability chart. The cutoff may be adjusted in the sidebar.

## Validation calibration

| Model | Default confidence cutoff | Validation accepted | Validation rejected | Accuracy among accepted |
|---|---:|---:|---:|---:|
| CNN | 0.5903 | 92.0% | 8.0% | 94.8% |
| MLP | 0.5117 | 92.3% | 7.7% | 91.7% |

The validation acceptance rate is the observed result of applying both checks. The higher accuracy among accepted images is selective accuracy on this same in-distribution validation split; it is not an OOD-detection accuracy estimate.

## Illustrative smoke test

The actual CNN app path was exercised with three held-out Fashion-MNIST validation images, three unrelated photographs, and a blank image. Exact confidence scores, feature distances, and rejection reasons are in `results/metrics/ood_example_results.json`.

| Input | Actual UI result |
|---|---|
| Validation sneaker | Sneaker |
| Validation dress | Dress |
| Validation bag | Bag |
| Dog photograph | Unsupported Image (low confidence and feature distance) |
| Car photograph | Unsupported Image (feature distance) |
| Landscape photograph | Unsupported Image (feature distance) |
| Blank image | Unsupported Image (input validation) |

These seven examples are a smoke test only, not a representative benchmark. The external photographs are documented in `tests/fixtures/ood/README.md`.

## Limitations and error risks

Softmax scores are normalized over the ten known classes and can be high for unrelated inputs. Feature-distance rejection is also approximate: unrelated objects can resemble a learned feature cluster and be falsely accepted; unusual but valid clothing images can fall outside validation ranges and be falsely rejected. The confidence and distance limits are calibrated on one Fashion-MNIST validation split, not on a broad collection of OOD data. Results from three unrelated photos cannot establish general OOD performance. Treat accepted predictions on natural photographs as uncertain and keep the warning in the app visible.

## Smoke-test image sources

- Dog: Mohanraj55, [Dog photos.jpg](https://commons.wikimedia.org/wiki/File:Dog_photos.jpg), CC0 1.0.
- Car: Al Dorecl Sina, [Car Photography.jpg](https://commons.wikimedia.org/wiki/File:Car_Photography.jpg), CC0 1.0.
- Landscape: Akhmas Malik, [Landscape photo.JPG](https://commons.wikimedia.org/wiki/File:Landscape_photo.JPG), CC BY-SA 3.0.

## DeepFashion upload screening

DeepFashion uses the existing trained ResNet18 as a shared gate before any model can display category or attribute results. It combines maximum softmax confidence, normalized category entropy, top-two probability margin, class-conditional diagonal Mahalanobis distance over the saved 512-dimensional encoder features, and basic image checks (decode, dimensions, aspect ratio, blankness, contrast). Rejected uploads show an unsupported-image message; borderline or low-quality uploads show an ambiguous warning without category or attribute output. The original weights and Fashion-MNIST path are unchanged.

`scripts/calibrate_deepfashion_ood.py` fits prototypes/scales using 20,000 randomly selected images from the official validation split and sets quantile limits using a disjoint 20,000-image half (seed 42, full-image preprocessing matching uploads). Confidence p01/p05 and entropy/class-distance p95/p99 define reject/warning tails. A stricter display gate uses confidence p60, margin p10, entropy p90, and class-distance p90. The calibration file records the checkpoint SHA-256 and is refused by the app if it does not match the saved ResNet18. No test partition data is used. On this run, the selected cutoffs were confidence p01/p05 = 0.1728/0.2232, entropy p95/p99 = 0.6199/0.6853, confidence display p60 = 0.5985, margin display p10 = 0.0419, and entropy display p90 = 0.5853. The feature-distance cutoffs are class-conditional and are recorded in the calibration JSON.

The named synthetic document/noise, blank, ambiguous, dog, car, and landscape checks are software smoke tests, not a representative OOD benchmark. A finite set of controls cannot demonstrate general recognition of unrelated images. The ResNet18 is not a dedicated semantic OOD model; confusing or adversarial inputs may still pass, while valid unusual clothing can be warned or rejected. If calibration is unavailable or mismatched, the app does not show a clothing prediction.

### Observed local smoke checks

With the included checkpoint and validation calibration, the local inference checks returned: car `warning`, dog `warning`, landscape `rejected`, synthetic text document `warning`, synthetic random noise `rejected` by feature distance, and blank image `rejected` by image-quality validation. Warning and rejected states both suppress category and attribute display. The Streamlit route displayed a `Cardigan` category for a real accepted validation clothing image; the blank-image route showed **Unsupported image**, no category metric, and the upload-again button. A corrupt byte upload raised no Streamlit exception and showed no category. The unchanged Fashion-MNIST route displayed `Dress` for its existing local dress fixture. These are individual software checks only and do not establish population-level performance.
