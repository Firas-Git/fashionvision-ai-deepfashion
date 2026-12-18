# Final Project Audit V2 — FashionVision AI

**Audit date:** 2026-12-17  
**Scope:** Development repository and curated `submission/` package. Existing checkpoints/results were preserved; no training was started and no dataset was downloaded.  
**Verdict: B — READY AFTER MINOR FIXES.**

## Executive finding

The submission package is assembled, testable, and suitable for delivery with its stated limitations. The existing Fashion-MNIST work and genuine DeepFashion three-epoch baseline outputs remain intact. The local DeepFashion dataset was revalidated end to end. Both application modes work from saved checkpoints without needing raw data merely to start inference; DeepFashion label names come from checkpoint metadata. A local dataset validation command is now provided. The strongest measured DeepFashion model for category prediction is ResNet18, while all attribute results remain weak.

The verdict is B rather than A because the original supplemental notebook sequence was not fully executed, fresh DeepFashion archive extraction is still a documented manual step, CUDA runs are not bitwise reproducible, and the DeepFashion app input lacks the bounding-box crop used during training. None of these limitations is concealed in the report or app.

## Status summary

| Area | Status | Evidence / qualification |
|---|---|---|
| Project separation and preservation | PASS | Fashion-MNIST and DeepFashion have separate models/results. Original project files and backup were not moved or deleted. |
| Submission package contents | PASS | `submission/` has code, 15 notebooks (14 originals plus the executed master), tests, reports, both task checkpoint sets, metrics/history, figures, fixtures, and instructions. Raw datasets and environments are excluded. |
| DeepFashion local dataset | PASS | `scripts/validate_deepfashion.py` succeeded against the already extracted local dataset: 289,222 paths, all resolved; 50 categories, 1,000 attributes; 10 overrides. |
| Dataset license/provenance | WARNING | Official source and non-commercial research terms are cited. Dataset files are not redistributed. The archive custody chain was not independently re-established in this audit. |
| Dataset preparation for a fresh machine | WARNING | Validator checks prepared files; it does not download/extract. `data/README.md` explains required paths and the case-collision map is included. Manual acquisition/extraction remains necessary for training/evaluation. |
| DeepFashion model implementation | PASS | Correct 50-way and 1,000-way heads, cross-entropy plus masked BCE-with-logits, validation-loss checkpointing. Saved checkpoint label maps are verified when local annotation maps exist. |
| Baseline experimental protocol | PASS | Histories contain three epochs; test metric files report all 40,000 test images per model. Validation selects checkpoints. Baseline attribute test metrics use fixed 0.5; validation threshold diagnostics are reported separately. |
| Optimization phase | WARNING | No longer optimization model run is reported. Existing phase-two validation diagnostics are preserved; their final diagnostic summary artifact is absent. No additional training was run. |
| DeepFashion preprocessing parity | WARNING | Benchmark training crops annotated boxes. Arbitrary uploads have no box; the app resizes them whole and states this limitation. |
| Test suite | PASS | Root: 9 passed. Submission copy: 8 passed, 1 skipped because Fashion-MNIST raw data is excluded. Both had one third-party pytest deprecation warning. |
| Compilation and package dependencies | PASS | `compileall` succeeds in root and submission; `pip check` reports no broken requirements in the existing Python 3.11.9 environment. A fresh dependency installation was not performed. |
| Notebooks | PASS for master; WARNING for originals | The 14-section master notebook executed all 14 code cells successfully with outputs saved. The original 14 notebooks pass static checks but were not executed as a complete sequence. |
| Streamlit startup | PASS | Submission copy started on localhost:8766; `/` and `/_stcore/health` returned HTTP 200 (`ok`). Server stopped afterward. |
| Application inference | PASS | Streamlit AppTest switched into DeepFashion with no annotation data installed, uploaded an actual official test-split image, displayed a category and attributes, and raised zero app exceptions. Fashion-MNIST fixture predictions were Bag, Dress, and Sneaker. No labels were used to tune DeepFashion inference. |
| Browser interaction | NOT VERIFIED | AppTest exercises the Streamlit script and upload widget; no external browser automation/session was used. |

## Dataset validation

The official benchmark page describes 289,222 images, 50 categories, 1,000 attributes, bounding boxes, and train/validation/test partitions: [CUHK DeepFashion Category and Attribute Prediction](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html).

The new local command `python scripts/validate_deepfashion.py` constructs the validated index and checks annotation alignment and every referenced image. Actual output:

```text
PASS: local DeepFashion Category and Attribute Prediction files are aligned.
Partition images: 289,222
Splits: train=209,222, val=40,000, test=40,000
Categories: 50; attributes: 1000
Unknown attribute entries: 0
Bounding boxes: 289,222; image paths resolved: 289,222
Windows path overrides: 10
```

The validator is read-only and performs no download or extraction. It fails clearly if required local paths are missing. For a new machine, official files must be obtained and prepared under the benchmark terms. Do not redistribute raw images or archives.

## Model comparison — actual saved full-test results

Each DeepFashion row covers the complete official test split (40,000 images). Attribute scores use the fixed baseline threshold of 0.5.

| Model | Best epoch | Category accuracy | Category macro-F1 | Attribute micro-F1 | Attribute macro-F1 |
|---|---:|---:|---:|---:|---:|
| MLP | 3 | 50.35% | 15.32% | 0.73% | 0.10% |
| Custom CNN | 3 | 42.42% | 8.02% | 0.96% | 0.06% |
| ResNet18 | 3 | 67.16% | 27.49% | 3.87% | 0.44% |

ResNet18 is strongest for category prediction among the available three-epoch baselines. It is not claimed to be converged or state of the art. Category support is highly skewed: four category IDs have no examples in each supplied split; among represented training categories, counts range from 11 to 52,138. Attribute positives range from 28 to 27,055 per attribute, and 314 attributes have fewer than 100 positive training examples. These diagnostics support imbalance as a concern, but the experiments do not isolate its causal contribution to weak F1.

Fashion-MNIST results are also preserved separately:

| Model | Test accuracy | Macro-F1 |
|---|---:|---:|
| MLP | 88.00% | 87.84% |
| CNN | 91.80% | 91.79% |

## Notebook verification

- Seven original Fashion-MNIST notebooks, seven original supplemental DeepFashion notebooks, and the new `DeepFashion_Complete_Project.ipynb` master are in the package (15 total). The master task did not modify the original notebooks.
- JSON/nbformat validation: PASS for the master; all original notebooks also pass static validation. Python AST parsing reports no code-cell syntax errors.
- The master has 14 sections and 14 code cells. It executed from the submission directory; all 14 cells completed, all outputs were saved, and there are no error outputs. It includes 9 PNG figures, 11 HTML table outputs, actual local dataset images with boxes/labels, saved histories/metrics, and checkpoint inference on official test images.
- The original 14 notebooks were statically checked but were not executed as a full ordered sequence. No training was started.

## Application verification

- Startup tested from the curated submission directory; health and root HTTP status were both 200.
- Fashion-MNIST inference on included fixtures: Bag, Dress, and Sneaker were supported.
- DeepFashion Streamlit script test used an actual official test-split image, resolved the selected ResNet18 checkpoint and checkpoint label maps without local annotation files, and rendered predicted category/attributes with zero exceptions. The test image’s ground-truth label was not read for selection or tuning.
- Invalid/corrupt/blank Fashion-MNIST input handling is covered by the automated suite.
- DeepFashion crop mismatch is disclosed in the app and README. No object detector or fabricated crop was added.

## Issues fixed in this delivery

| Issue | Severity | Resolution |
|---|---|---|
| Dataset exploration notebook referenced nonexistent `index.records` | High | Uses `index.paths` and `index.split_codes` now. |
| DeepFashion notebooks said data or results were unavailable | High | Updated to reflect completed baseline and pending optimization truthfully. |
| DeepFashion upload mode required full annotation files just to infer | High | App reads label maps from the selected checkpoint; when local annotation files exist, it still cross-checks them. |
| Fresh local dataset lacked a simple validation command | Medium | Added `scripts/validate_deepfashion.py`; it validates prepared data without network or extraction side effects. |
| Root pytest collected duplicate test files from the copied package | Medium | Added `pytest.ini` (`testpaths = tests`) in both root and submission. |
| Streamlit upload crop differed from benchmark preprocessing | Medium | Explicit notice added to app and README; no unsupported detector was introduced. |
| Delivery README and report were Fashion-MNIST-only or scattered | Medium | Added a single cross-project academic report, self-contained README, and an executed 14-section DeepFashion master notebook. |

## Reproduction and launch

From the `submission/` directory, install requirements and a matching CUDA-enabled PyTorch build if needed. The supplied checkpoints permit application inference without retraining:

```powershell
streamlit run app/streamlit_app.py
```

For DeepFashion training/evaluation, obtain the official data under its terms, manually prepare paths described in `data/README.md`, then run:

```powershell
python scripts/validate_deepfashion.py
python scripts/run_deepfashion.py train --model resnet18 --epochs 3 --batch-size 32 --workers 6 --run-name resnet18_reproduction
python scripts/run_deepfashion.py evaluate --model resnet18 --batch-size 32 --workers 0 --run-name resnet18_reproduction
```

Unique run names preserve the included checkpoints. Seed 42 and validation checkpoint selection are configured, but complete RNG state and deterministic CUDA settings are not; exact scores can vary. Test data must not be used for tuning.

## Final delivery checklist

- [x] All 15 notebooks (14 preserved originals plus the new master), source, app, scripts, tests, requirements, figures, result files, reports, and required baseline checkpoints are in `submission/`.
- [x] New DeepFashion master notebook: 14/14 code cells executed; outputs saved; 0 cell errors; 9 PNG figures and 11 HTML table outputs.
- [x] Raw DeepFashion images/archives, virtual environments, caches, pilot checkpoints, and original backup are excluded.
- [x] Checkpoint label maps allow DeepFashion inference without installing the dataset.
- [x] Local dataset validator passed against the already prepared dataset.
- [x] Root and submission test suites passed; compilation and dependency checks passed.
- [x] Streamlit startup and inference smoke checks passed.
- [x] Limitations and preliminary status are stated in app/docs.
- [ ] The original 14 notebooks were not executed as a full ordered sequence; external browser automation was not used. The new master notebook itself was fully executed.
- [ ] Fresh DeepFashion archive extraction remains a documented manual setup step.

## Final verdict

**B — READY AFTER MINOR FIXES.** The curated package can run its saved-checkpoint application and passes automated checks; the complete DeepFashion data validator passes on the prepared local dataset. Submit the academic report with its preliminary-result and preprocessing caveats. Full execution of the original 14 notebooks, external browser automation, bitwise reproducibility, and a fresh extraction script are not claimed as completed. The new master notebook itself was fully executed.
