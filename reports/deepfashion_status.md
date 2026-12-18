# DeepFashion Upgrade Status

## Scope and separation

The full official DeepFashion Category and Attribute Prediction coarse package supplied by the user is now integrated. Its data, checkpoints, and metrics are isolated under `data/raw/DeepFashion/`, `data/deepfashion/`, `models/deepfashion/`, and `results/deepfashion/`. The Fashion-MNIST project, its model checkpoints, existing result/figure/metric files, and seven executed notebooks were not changed.

## Dataset validation

The input package consisted of `img.zip` (2,681,199,362 bytes), `Anno_coarse.zip` (17,362,434 bytes), and `list_eval_partition.txt` (22,150,149 bytes). Both ZIP archives passed complete member CRC checks. The image archive has 294,852 entries (289,229 JPEGs); the annotation archive has six official list files. The annotation archive was extracted to `data/raw/DeepFashion/Anno_coarse/`; images were extracted under `data/deepfashion/img/`.

The official partition declares 289,222 unique image paths: 209,222 train, 40,000 validation, and 40,000 test. Category, attribute, and bounding-box annotation lists each align to all 289,222 paths. The verified mapping contains 50 categories (official IDs 1?50 mapped to zero-based indices) and 1,000 full attribute names. Attribute values use 1=present, -1=absent, and 0=unknown; this package contains 1 and -1 only. Unknown values, if present, are masked in training loss and F1 calculation. Bounding boxes have valid positive geometry. Every partition path resolves to an image.

Seven archive JPEGs are outside the official partition and are excluded from train/validation/test. Ten case-only filename pairs collide on Windows. Both versions were preserved: the second spellings were extracted under unique paths, with original-to-extracted mappings in `data/raw/DeepFashion/windows_path_overrides.json`. The full index and each real-data run validated the resolved paths. The partial 20,000-row `Anno_fine` package was not used.

## Training and held-out results

Each architecture was trained from scratch for 3 epochs with seed 42, batch size 32, the full official train and validation splits, and the RTX 3050 (`cuda`). Validation loss selected the checkpoint. Final metrics use the complete official 40,000-image test partition; the test split was not used for model selection. Attribute macro-F1 is averaged over all 1,000 attribute columns, with zero used where a column has no known positive/predicted examples.

| Model | Best epoch | Test accuracy | Category macro-F1 | Attribute micro-F1 | Attribute macro-F1 |
|---|---:|---:|---:|---:|---:|
| MLP | 3 | 50.35% | 15.32% | 0.73% | 0.10% |
| Custom CNN | 3 | 42.42% | 8.02% | 0.96% | 0.06% |
| ResNet18 | 3 | 67.16% | 27.49% | 3.87% | 0.44% |

Exact values and per-run metadata are stored in `results/deepfashion/{mlp,cnn,resnet18}_test_metrics.json`; epoch histories are stored alongside them. Checkpoints are `models/deepfashion/{mlp,cnn,resnet18}_best.pt`. A separate small ResNet18 pipeline pilot is retained with a `_v2` prefix. The earlier preliminary pilot metric file is retained as historical output, not used in the comparison.

These are preliminary three-epoch results, not converged benchmark claims. ResNet18 performed best in this short run. Attribute scores are weak, and the low category macro-F1 relative to accuracy indicates uneven performance across the 50 categories. Longer training, class/attribute imbalance treatment, and per-class error analysis are needed before drawing strong conclusions. No performance is inferred from Fashion-MNIST.

## Implementation and commands

`src/deepfashion.py` parses the full official annotation lists together with `list_eval_partition.txt`, validates alignment and image paths, maps categories/attributes, and provides split-specific datasets. `scripts/run_deepfashion.py` supports MLP, custom CNN, and ResNet18 training/evaluation. Validation and test workers are capped at two persistent workers on Windows; training workers are persistent to avoid repeated serialization of the large annotation index.

```powershell
python scripts/run_deepfashion.py train --model mlp --epochs 3 --batch-size 32 --workers 6
python scripts/run_deepfashion.py evaluate --model mlp --batch-size 32 --workers 0
```

Substitute `cnn` or `resnet18` for the model. The Streamlit app is launched from the repository root with `streamlit run app/streamlit_app.py`; its DeepFashion mode loads only the matching DeepFashion checkpoint. Softmax confidence is not a reliable general OOD guarantee; a separate labeled unrelated-image set is still needed to measure OOD false-accept and false-reject rates.

## Official-source acquisition history

The official benchmark page is https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html. The page's Google Drive root URL is https://drive.google.com/drive/folders/0B7EVK8r0v71pQ2FuZ0k0QnhBQnc?resourcekey=0-NWldFxSChFuCpK4nzAIGsg&usp=sharing; its README names `Img/img.zip`, coarse annotations, and `Eval/list_eval_partition.txt`. In the earlier acquisition investigation, `gdown` folder-list requests returned HTTP 401, while the keyed README file download returned HTTP 200. The official Baidu alternative returned HTTP 200 at its share page but its listing API requested verification; no verification was bypassed. The user later supplied the official files manually, so this access issue is resolved for the current project.
