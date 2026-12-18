# Dataset layout and provenance

## Fashion-MNIST

The original Fashion-MNIST experiment remains separate. Its models, metrics, figures, and executed notebook outputs are not DeepFashion results and are not changed by the DeepFashion pipeline.

## DeepFashion Category and Attribute Prediction

The manually supplied files are the official coarse Category and Attribute Prediction resources described on the [official benchmark page](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html). Place the archives under `data/raw/DeepFashion/`:

```text
data/raw/DeepFashion/
  img.zip
  Anno_coarse.zip
  list_eval_partition.txt
```

The validated annotations are extracted under `data/raw/DeepFashion/Anno_coarse/`; images are extracted under `data/deepfashion/img/`. The loader reads the official full lists `list_category_cloth.txt`, `list_attr_cloth.txt`, `list_category_img.txt`, `list_attr_img.txt`, and `list_bbox.txt`, aligned by path with `list_eval_partition.txt`. It maps category IDs 1–50 to indices 0–49 and reads attribute labels as 1=present, -1=absent, and 0=unknown (masked in loss and metrics). The supplied archive contains -1 and 1 labels and no 0 values.

The archive contains seven JPEGs that are not listed in the official partition; they are excluded. It also contains ten case-only filename pairs that cannot both be represented by their original names on Windows. The second spelling of each collision is extracted to a unique path and mapped in `data/raw/DeepFashion/windows_path_overrides.json`; the index validates that all partition paths resolve. This preserves both archive members without silently overwriting one.

`src/deepfashion.py` validates annotation alignment, category/attribute dimensions, bounding boxes, and image existence before a run. Training and evaluation artifacts are isolated in `models/deepfashion/` and `results/deepfashion/`. Use `python scripts/run_deepfashion.py train --model mlp|cnn|resnet18` and then `python scripts/run_deepfashion.py evaluate --model mlp|cnn|resnet18`; use a unique `--run-name` for additional runs because existing artifacts are protected from overwrite. The standard loader uses the official partition and never substitutes the partial 20,000-image fine-annotation package.

The annotation archive passed ZIP CRC checks, and the image archive passed member CRC checks. See `reports/deepfashion_status.md` for measured run status and dataset validation details. Softmax scores and attribute predictions do not guarantee that an image is in-distribution; a separate labeled OOD dataset is required to measure rejection performance.
