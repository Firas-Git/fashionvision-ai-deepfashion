# FashionVision AI — Submission Package

This package contains the original Fashion-MNIST classification project and a separate DeepFashion category/attribute prediction extension. Baselines and results are preserved as measured; DeepFashion runs are preliminary three-epoch experiments. The main DeepFashion presentation is the executed notebook `notebooks/DeepFashion_Complete_Project.ipynb` (14 sections, 14 executed code cells, saved plots/tables/images).

## Contents

- `src/`: data, models, training, evaluation, and inference modules.
- `app/streamlit_app.py`: local Streamlit demo.
- `scripts/`: DeepFashion training/evaluation, local validation, OOD helpers, and notebook utilities.
- `notebooks/`: seven original Fashion-MNIST notebooks, seven original supplemental DeepFashion notebooks, and one executed DeepFashion master presentation notebook (15 total).
- `models/`: Fashion-MNIST MLP/CNN and DeepFashion MLP/CNN/ResNet18 baseline checkpoints.
- `results/`: Fashion-MNIST metrics, predictions, and figures; DeepFashion baseline histories, test metrics, and validation diagnostics.
- `reports/`: final academic report, audit, data/methodology notes, and presentation outlines.
- `tests/`: automated tests and small non-dataset fixtures.

## Main DeepFashion academic notebook

Open `notebooks/DeepFashion_Complete_Project.ipynb` in Jupyter Notebook or VS Code. It consolidates the benchmark, real-data exploration, preprocessing, three architectures, multi-task objective, saved training histories, genuine evaluation metrics, validation diagnostics, ResNet18 inference examples, application workflow, limitations, and references. All 14 code cells were executed successfully and their outputs are saved in the notebook. Training is guarded by `RUN_TRAINING = False`; opening or running all cells does not start training.

To rerun it, activate the environment described below, start Jupyter from this `submission/` directory, open the notebook, and select **Run All**. For image-level cells, install the official dataset at the documented local paths first. If it is absent, those cells display a clear message while saved metrics/histories remain available. The seven original DeepFashion notebooks are retained as supplemental material.

## Environment setup

Use Windows with Python 3.11.9. From this directory:

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install a PyTorch build compatible with the local CUDA driver/GPU using the [official PyTorch selector](https://pytorch.org/get-started/locally/) if the default package does not provide CUDA. All project code runs locally.

## Run the application

```powershell
streamlit run app/streamlit_app.py
```

The app has independent Fashion-MNIST and DeepFashion modes and loads each mode’s matching saved checkpoint. DeepFashion inference gets category and attribute names from its checkpoint, so it does not require the raw dataset to be installed. If local annotations are present, their label maps are checked against the checkpoint. Fashion-MNIST data is needed for retraining, not for inference with the supplied checkpoints.

DeepFashion training/evaluation inputs are cropped using annotated clothing boxes. Uploaded images do not contain those annotations and are resized whole. Framing and background differences may affect predictions; this limitation is displayed in the app. Softmax scores do not establish that an upload is in-distribution.

### DeepFashion image rejection

Before showing any DeepFashion category or attribute scores, the app checks image validity and applies a post-hoc ResNet18 screen: maximum softmax confidence, category entropy, top-two margin, and class-conditional diagonal Mahalanobis distance over the saved 512-dimensional encoder features. The screen does not modify weights. Rejected uploads show an **Unsupported image** message; ambiguous or low-quality uploads show a warning and no clothing predictions. Fashion-MNIST inference is unchanged.

The included `results/deepfashion/ood_calibration.json` was calibrated using only the official validation split: a seeded disjoint 20,000-image half fits feature prototypes/scales and another 20,000-image half sets thresholds. Warning/rejection tail thresholds are confidence p05/p01 and entropy/distance p95/p99. The display gate uses confidence p60, top-two margin p10, entropy p90, and class-distance p90. The artifact records the checkpoint hash; the app withholds predictions if the calibration is missing or does not match the saved ResNet18. Recreate it only with the locally prepared validation data using `python scripts/calibrate_deepfashion_ood.py`; no test data is used.

OOD screening is heuristic and cannot guarantee rejection of all unrelated images. Some real clothing images may receive a warning; unrelated or adversarial inputs may still resemble learned features and pass. Synthetic text/noise fixtures and the few supplied non-fashion photos are smoke tests, not a representative OOD benchmark. See `reports/ood_rejection.md` for method and limitations.

## DeepFashion data and license

Raw DeepFashion images and archives are deliberately excluded. Obtain the official Category and Attribute Prediction resources from the [CUHK benchmark page](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html) and comply with its non-commercial research terms. Do not redistribute the dataset images or archives with this package.

A portable archive extraction script is not included. Follow `data/README.md` to place the partition file, full coarse annotation lists, images, and Windows collision mapping in the expected locations. Then validate the already prepared local data:

```powershell
python scripts/validate_deepfashion.py
```

The validator downloads/extracts nothing. It checks required directories/files, annotation alignment, category/attribute dimensions, split counts, boxes, path aliases, and all referenced image files. For the app alone, neither the raw images nor annotations are required.

## Reproduce the saved baseline protocol

After preparing and validating DeepFashion locally, use unique run names so the included baseline artifacts remain untouched:

```powershell
python scripts/run_deepfashion.py train --model resnet18 --epochs 3 --batch-size 32 --workers 6 --run-name resnet18_reproduction
python scripts/run_deepfashion.py evaluate --model resnet18 --batch-size 32 --workers 0 --run-name resnet18_reproduction
```

The baseline protocol used seed 42, AdamW, 3e-4 learning rate, 1e-4 weight decay, batch size 32, and validation-loss checkpoint selection. Exact weight-level replay is not guaranteed because complete RNG state and deterministic CUDA settings were not recorded. Evaluation uses the official test partition; do not tune parameters or thresholds on test results.

Fashion-MNIST commands:

```powershell
python run_project.py environment
python run_project.py train
python run_project.py evaluate
```

Run checks:

```powershell
python -m pytest -q
python -m compileall -q src app scripts run_project.py
```

The Fashion-MNIST data-dependent test is skipped when its raw data is absent. The package includes checkpoints and saved metrics so the demo does not need retraining.

## Measured baseline results

DeepFashion results use 40,000 test images per model:

| Model | Category accuracy | Category macro-F1 | Attribute micro-F1 | Attribute macro-F1 |
|---|---:|---:|---:|---:|
| MLP | 50.35% | 15.32% | 0.73% | 0.10% |
| Custom CNN | 42.42% | 8.02% | 0.96% | 0.06% |
| ResNet18 | 67.16% | 27.49% | 3.87% | 0.44% |

ResNet18 is strongest for category prediction among the available three-epoch baselines. Attribute performance is weak. These are preliminary measurements, not converged results. Validation-only threshold analyses are not test metrics.

Original Fashion-MNIST test results:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| MLP | 88.00% | 87.84% |
| CNN | 91.80% | 91.79% |

See `reports/FINAL_PROJECT_REPORT.md` for methodology, interpretation, and limitations; see `reports/FINAL_PROJECT_AUDIT_V2.md` for verification status and unresolved items.

