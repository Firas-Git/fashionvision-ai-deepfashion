# Final Project Audit — FashionVision AI

**Audit date:** 2026-12-17  
**Scope:** Current repository state, saved baseline artifacts, current local dataset files, automated tests, notebook structure, and Streamlit startup.  
**Verdict: C. NOT READY — IMPORTANT ISSUES REMAIN.**

## 1. Executive summary

The repository contains a functioning, isolated Fashion-MNIST project and a real-data DeepFashion multi-task baseline. The official coarse package files present locally were indexed and validated against all partition paths and annotations. Three DeepFashion architectures have genuine three-epoch held-out results; ResNet18 is strongest on category accuracy and category macro-F1, but all attribute scores are very weak. The existing nine automated tests pass, Python modules compile, dependencies in the existing environment pass `pip check`, and the Streamlit server starts and responds over HTTP.

The project is **not ready for an unqualified final academic submission**. The DeepFashion training path crops images using benchmark bounding boxes, while the app cannot crop user uploads and instead resizes the full image. Notebook cells included stale claims that the data was unavailable, and a dataset notebook contained a runtime attribute error; those issues were corrected. The DeepFashion experiment histories omit several configuration details needed for exact reproduction, the optimization phase is incomplete, and notebook execution in sequence has not been verified. Reproducibility is therefore partial, and the app’s DeepFashion scores should be presented with the crop mismatch caveat.

## 2. Overall project readiness

| Area | Status | Finding |
|---|---|---|
| Repository separation and core artifacts | PASS | Fashion-MNIST and DeepFashion have separate data, checkpoints, and metrics namespaces. |
| DeepFashion local dataset structure and annotation alignment | PASS | Fresh validation covered all official partition rows and images. |
| DeepFashion provenance | WARNING | The official CUHK benchmark page describes 289,222 images, 50 categories, 1,000 attributes, boxes and partitions. Local archive receipt metadata says the archives were manually supplied and CRC checked; the audit did not independently verify their chain of custody. |
| Baseline metric calculations | PASS | Code uses category accuracy/macro-F1 and masked attribute F1; saved metrics cover all 40,000 test rows per baseline model. |
| Optimization experiments | WARNING | Validation diagnostics and baseline preservation artifacts exist. No longer optimization model run is present, and no active Python training process was observed during this audit. |
| Reproducibility | WARNING | Commands and environment are documented, but DeepFashion histories do not record the full run configuration, and exact CUDA determinism is not enabled. |
| Notebooks | WARNING | Fourteen notebook files are valid and code cells parse, but full ordered execution was not run. Five DeepFashion notebook content issues were corrected. |
| Streamlit startup | PASS | The local server health endpoint and root page both returned HTTP 200. |
| DeepFashion upload parity | WARNING | Training uses annotated box crops; uploaded images are resized without a box. The app now discloses this mismatch. |
| Submission packaging | WARNING | A curated `submission/` directory now contains selected deliverables and excludes local environments, raw datasets, and pilot checkpoints. |

## 3. Repository completeness

The top-level layout is coherent: `src/` contains reusable model/data/train/evaluation code; `app/` contains the Streamlit UI; `scripts/` contains acquisition, training, diagnostics, and notebook helpers; `tests/` contains nine tests; `notebooks/` has seven Fashion-MNIST and seven DeepFashion notebooks; `models/`, `results/`, `reports/`, and `data/` separate artifacts by purpose.

### Deliverable inventory

- Source: `src/`, `app/streamlit_app.py`, `run_project.py`, and `scripts/`.
- Environment: `requirements.txt`; the local `.venv` and `.venv311` directories are machine-specific and should be excluded.
- Notebooks: seven original Fashion-MNIST notebooks and seven supplemental DeepFashion notebooks.
- Fashion-MNIST: two best checkpoints under `models/`; metrics, prediction CSVs, figures, and OOD calibration/examples under `results/`.
- DeepFashion baselines: MLP, CNN, ResNet18 checkpoints, three training histories, three full test metric files, and phase-two validation diagnostics.
- Reports: methodology, final Fashion-MNIST report, DeepFashion status, presentation outlines, and OOD note.
- Data: Fashion-MNIST local files and official DeepFashion resources. Do not redistribute DeepFashion images or archives; project documentation correctly points to the official source and non-commercial research terms.

The repository root remains a development workspace with local data and environments. A curated copy is available at `submission/`; it excludes raw data and environments. No original project files or baseline results were deleted or overwritten in this audit.

## 4. Dataset validation results

**Status: PASS for local structure and alignment; WARNING for independent provenance verification.** The current `DeepFashionIndex` was constructed with image verification enabled. It checked the current annotation files and all referenced image paths:

- Partition rows: **289,222**; unique partition paths enforced by the loader.
- Train/validation/test: **209,222 / 40,000 / 40,000**.
- Categories/attributes: **50 / 1,000**.
- Category, attribute, and bounding-box annotations: each aligned to every partition path according to the existing acquisition record and loader checks.
- Unknown attribute labels: **0** in the supplied coarse package. Code masks `0` values in loss and F1 if encountered.
- Bounding boxes: positive geometry is checked; training/evaluation crop uses the clipped box.
- RGB conversion, resize to 224×224, and ImageNet normalization are implemented.
- Seven unpartitioned archive JPEGs are excluded; ten Windows case-only collisions are represented using the recorded path overrides.
- The loader rejects duplicate partition paths and duplicate/missing annotation rows, reducing split leakage risk. Partition rows are mutually exclusive by one split code per unique path.

The official benchmark page lists 289,222 images, 50 categories, 1,000 attributes, bounding boxes, and train/validation/test partitions: [CUHK DeepFashion Category and Attribute Prediction Benchmark](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html). Current archive CRC claims and collision counts come from the project’s acquisition metadata/status record; this audit did not rerun ZIP CRC checks because the archives are not required to validate the extracted files.

## 5. Model implementation findings

**Status: PASS for core model task definitions; WARNING for training reproducibility detail.** The DeepFashion MLP, custom CNN, and scratch-initialized ResNet18 each return category logits of width 50 and attribute logits of width 1,000. Category loss is cross-entropy. Attribute loss is elementwise binary cross-entropy with logits, averaged over known labels; unknown labels are masked. The MLP/CNN Fashion-MNIST models accept one-channel 28×28 input and emit ten logits.

DeepFashion training uses AdamW at 3e-4 with weight decay 1e-4; baseline training uses batch size 32, seed 42, CUDA when available, and validation combined loss for checkpoint selection. No learning-rate scheduler or mixed precision is implemented. No AMP or scheduler is claimed by the README. Checkpoints use `weights_only=True` loading and store label maps; the app verifies those maps. The training script seeds Torch and CUDA, but does not enable deterministic CUDA algorithms or record Python/NumPy/data-loader RNG states, so exact bitwise replay is not guaranteed. Histories store epoch metrics but omit key run configuration such as batch size, seed, optimizer, worker count, and code version.

## 6. Experimental validity findings

**Status: PASS for baseline held-out protocol; WARNING for threshold and optimization deliverables.** Saved baseline histories contain train and validation loss/metrics for all three epochs. The script selects a checkpoint by validation loss; the test split is only consumed by the evaluate action (or the explicitly labeled pilot subset path). The supplied full baseline metric files each identify the official 40,000-image test split and checkpoint epoch 3.

Category accuracy and macro-F1 are computed using sklearn. Attribute micro-F1 and macro-F1 are calculated over known labels; per-attribute undefined F1 values are represented as zero. Baseline attribute test metrics use a fixed sigmoid threshold of 0.5. The phase-two diagnostic code searches a validation-only global threshold, and the saved per-attribute validation CSV contains the 0.5 and tuned validation results. No test threshold search was found. The baseline report must distinguish fixed-threshold test scores from validation threshold diagnostics.

The optimization phase is not a completed model comparison. Phase-two material contains baseline preservation hashes, category/attribute frequency summaries, ResNet18 validation predictions and per-class/per-attribute diagnostics. The diagnostic run is incomplete: its expected summary JSON is absent. There are no longer-run optimized checkpoints or full optimization test metrics. No training was launched for this audit.

## 7. Model performance comparison

All three rows are from the saved full-test baseline metrics (40,000 images each):

| Model | Category accuracy | Category macro-F1 | Attribute micro-F1 | Attribute macro-F1 |
|---|---:|---:|---:|---:|
| MLP | 50.35% | 15.32% | 0.73% | 0.10% |
| Custom CNN | 42.42% | 8.02% | 0.96% | 0.06% |
| ResNet18 | 67.16% | 27.49% | 3.87% | 0.44% |

ResNet18 leads the available short baseline runs on category accuracy and macro-F1. The large accuracy/macro-F1 gap indicates poor performance on lower-support categories; the saved diagnostics show substantial class imbalance. Attribute F1 is very low for all models, consistent with severe label imbalance and the fixed 0.5 test cutoff producing very few predicted positives. The validation threshold analysis explores a different operating point but is not a held-out test result. The evidence supports “best among these three short runs,” not convergence, generalization beyond the benchmark, or state-of-the-art performance.

## 8. Notebook audit

**Status: WARNING.** The repository contains exactly 14 notebooks: seven original and seven DeepFashion. All 14 parse as nbformat v4; all code cells parse as Python syntax; saved outputs were preserved. The audit did not execute all notebooks in order, so imports, runtime paths, and output freshness across the full sequence remain unverified.

Issues found and fixed:

- `02_Dataset_Exploration.ipynb` referenced nonexistent `index.records`; it now uses `paths` and `split_codes`.
- `01_Project_Introduction.ipynb`, `03_Data_Preprocessing.ipynb`, and `07_Final_Conclusions.ipynb` contained stale claims that official data or metrics were unavailable. Those statements now reflect the completed baseline and pending optimization work.
- `05_Model_Training.ipynb` now distinguishes completed baselines from commands for additional runs.
- Notebook code cells passed syntax parsing after these edits. Full notebook execution remains unverified.

## 9. Streamlit application audit

**Status: PASS for startup and direct checkpoint inference smoke tests; WARNING for full browser interaction.** Started with `python -m streamlit run app/streamlit_app.py --server.headless true --server.port 8765`; `/_stcore/health` returned `200 ok` and `/` returned HTTP 200. The server was then stopped cleanly. The app has separate Fashion-MNIST and DeepFashion modes, matching checkpoint paths, label-map checks, RGB conversion, and user-facing limitations around softmax/OOD certainty. Invalid image decoding is caught in the shared image path.

Direct Fashion-MNIST CNN inference supported the three included fixture images (Bag, Dress, Sneaker). Direct DeepFashion ResNet18 inference completed on three official test images (rows 0, 10,000, and 30,000); their labels were deliberately ignored and no tuning was done. These checks exercised the saved checkpoints and preprocessing, not browser upload interaction. The test suite covers malformed/blank Fashion-MNIST uploads. A concrete preprocessing mismatch was identified: DeepFashion training crops each annotated bounding box; an arbitrary app upload has no benchmark box and is resized whole. The app now displays an explicit note about this framing mismatch. No model weights were modified.

## 10. Automated test results

- `python -m pytest -q` from the repository root: **9 passed**, 1 third-party pytest deprecation warning, 8.96 seconds.
- `python -m pytest -q` from the curated `submission/` directory: **8 passed, 1 skipped** (the Fashion-MNIST raw dataset is deliberately excluded), 1 third-party deprecation warning, 9.00 seconds.
- `.\.venv311\Scripts\python.exe -m compileall -q src app scripts run_project.py`: completed successfully with the test command.
- `python -m pip check`: **no broken requirements found** in the existing Python 3.11.9 environment.
- Notebook JSON/nbformat validation and Python AST parsing: **14 notebooks valid; no code syntax errors**.
- DeepFashion dataset index validation: **passed** with all 289,222 referenced images resolving.
- Streamlit startup/HTTP health: **passed**.
- Fresh dependency installation, full ordered notebook execution, training command, full test reevaluation from checkpoints, and browser upload inference: **NOT VERIFIED**.

## 11. Academic quality assessment

The project has a clear progression from an original Fashion-MNIST classification study to a separate DeepFashion multi-task study. It explains model families, loss functions, metrics, and the held-out protocol. Baseline results are honest about the short three-epoch duration and weak attributes. The presentation outline agrees with the measured baseline table.

Academic weaknesses to address before delivery: label imbalance is substantial; macro-F1 and per-category evidence should receive more emphasis than accuracy alone; attribute performance is weak; threshold-calibrated validation numbers must not be presented as test results; upload preprocessing differs from benchmark preprocessing; and the optimization phase should either be completed and measured or explicitly described as pending. The existing Fashion-MNIST report is internally consistent with its saved test metrics (MLP 88.00%, CNN 91.80%).

## 12. Issues discovered and fixes applied

| Issue | Severity | Impact | Resolution |
|---|---|---|---|
| DeepFashion dataset exploration notebook used nonexistent `index.records` | High | Notebook would fail at runtime despite valid syntax | Corrected to `index.paths` and split code counts. |
| Three DeepFashion notebooks said data/metrics were unavailable | High | Misrepresented current project status and contradicted genuine saved experiments | Updated introduction, preprocessing, and conclusion text; retained baseline metrics. |
| DeepFashion upload preprocessing differs from training bbox crops | High | Inference distribution differs; prediction score/quality may be affected | Added visible app disclosure; no unsupported crop inference added. |
| DeepFashion run history omits full configuration and deterministic replay state | Medium | Exact reproduction and comparison audit are harder | Documented as remaining limitation; existing results preserved. |
| Longer optimization experiments not completed | Medium | No evidence yet that optimization improves baseline | Marked pending; no additional training launched. |
| Fresh dataset preparation is not scripted end to end | High | A new user must manually extract official archives and recreate the Windows collision mapping before training; the acquisition helper attempts download only and does not prepare the dataset | Included the existing collision-map and acquisition metadata in `submission/`, and documented the manual precondition. A portable extraction/validation command remains to be added. |
| Pytest collection collided with copied submission files | Medium | Root-level pytest initially collected duplicate test modules from both project and delivery copies | Added `pytest.ini` with `testpaths = tests`; root and submission suites now collect their own tests successfully. |
| Full notebook sequence and browser upload inference not executed | Medium | Runtime behavior beyond static checks/startup is not established | Marked NOT VERIFIED. |
| Archive provenance not independently re-established | Low | Extracted data validity does not prove custody of supplied archives | Official benchmark source cited; project’s CRC/acquisition record retained. |

## 13. Remaining limitations

- Three epochs are preliminary and may underfit, especially for the 1,000-attribute task.
- Category and attribute imbalance are substantial; the baseline uses equal scalar weights for the two task losses and a fixed 0.5 attribute test threshold.
- Attribute macro-F1 assigns zero to attributes with no true/predicted positives, which should be stated when presenting it.
- Exact CUDA determinism is not configured, and the history files do not capture all hyperparameters.
- The app cannot reproduce annotated-box cropping for uploads without a detector or user-provided box.
- OOD examples are only a small smoke-test set and do not establish general OOD detection performance.
- Supplemental DeepFashion notebooks have not been run end to end after correction.
- The project root includes local environments and data; use the curated `submission/` copy, which omits both and does not redistribute DeepFashion images or archives.

## 14. Exact reproduction instructions

Use Windows with Python 3.11.9 from the repository root. Create/activate a local environment and install requirements; install the CUDA-enabled PyTorch build appropriate to the local GPU using the official PyTorch selector. Obtain the official DeepFashion Category and Attribute Prediction resources from the [CUHK benchmark page](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html) under its non-commercial research terms; do not include images/archives in a submission copy. Follow `data/README.md` for paths. **Precondition:** manually place the partition file, extract coarse annotations, and extract every referenced image while preserving both case-collision files using the included `data/raw/DeepFashion/windows_path_overrides.json`. The repository does not yet include a portable extraction tool; `scripts/acquire_deepfashion.py` only attempts public downloads. After data is prepared and `DeepFashionIndex` validates, run:

```powershell
python -m pip install -r requirements.txt
python scripts/run_deepfashion.py train --model mlp --epochs 3 --batch-size 32 --workers 6 --run-name mlp_reproduction
python scripts/run_deepfashion.py evaluate --model mlp --batch-size 32 --workers 0 --run-name mlp_reproduction
python scripts/run_deepfashion.py train --model cnn --epochs 3 --batch-size 32 --workers 6 --run-name cnn_reproduction
python scripts/run_deepfashion.py evaluate --model cnn --batch-size 32 --workers 0 --run-name cnn_reproduction
python scripts/run_deepfashion.py train --model resnet18 --epochs 3 --batch-size 32 --workers 6 --run-name resnet18_reproduction
python scripts/run_deepfashion.py evaluate --model resnet18 --batch-size 32 --workers 0 --run-name resnet18_reproduction
python -m pytest -q
python -m compileall -q src app scripts run_project.py
streamlit run app/streamlit_app.py
```

Unique run names preserve current checkpoint and metric files. Training histories record epoch metrics. For Fashion-MNIST, use `python run_project.py environment`, `python run_project.py train`, and `python run_project.py evaluate` after its data is available. These commands reproduce the workflow, but exact numerical identity is not promised because deterministic CUDA behavior and full RNG-state capture are not configured.

## 15. Final delivery checklist

- [x] Include source, app, scripts, README, requirements, required notebooks, reports, baseline checkpoints, genuine metrics/history, and relevant figures.
- [x] Keep Fashion-MNIST and DeepFashion artifacts separately named and explained.
- [x] Preserve the original project and all valid baseline outputs.
- [x] Correct stale DeepFashion notebook status and a broken dataset notebook cell.
- [x] Create a curated `submission/` copy; local environments, caches, raw data, and the original backup are excluded.
- [x] The curated copy excludes raw DeepFashion images and archives and includes provenance and local acquisition instructions.
- [x] Clearly label the longer optimization experiments as pending; do not present them as completed results.
- [ ] If demonstrating DeepFashion uploads, explain that full-image upload preprocessing differs from annotated-box training preprocessing.
- [ ] Add a portable dataset extraction/validation workflow, run notebooks in documented order, and verify browser upload interaction in both app modes.

## Final verdict

**C. NOT READY — IMPORTANT ISSUES REMAIN.** The corrected project is technically functional and has genuine, leak-aware baseline results. The unresolved bbox preprocessing mismatch, incomplete optimization phase, and unverified full notebook/app inference path are important enough that the final academic submission should explicitly address them before being represented as fully validated.

