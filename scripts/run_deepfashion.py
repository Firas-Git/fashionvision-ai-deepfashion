"""Train/evaluate a DeepFashion multitask model in separate artifact folders."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, f1_score

from src.config import DEEPFASHION_ANNOTATIONS_DIR, DEEPFASHION_DIR, DEEPFASHION_CHECKPOINT_DIR, DEEPFASHION_RESULTS_DIR
from src.deepfashion import DeepFashionDataset, DeepFashionIndex, annotation_metadata, build_deepfashion_model, multitask_loss


def make_loaders(batch_size, workers):
    index = DeepFashionIndex(image_root=DEEPFASHION_DIR, annotation_dir=DEEPFASHION_ANNOTATIONS_DIR)
    datasets = {split: DeepFashionDataset(split, annotation_index=index) for split in ("train", "val", "test")}
    # On Windows, each worker process pickles the shared in-memory annotation index.
    # Keep the training worker pool persistent and cap validation/test at two
    # persistent workers. This avoids repeatedly serializing the large annotation
    # index while allowing image decoding to proceed in parallel on Windows.
    eval_workers = min(workers, 2)
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, num_workers=workers,
                            pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0),
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False, num_workers=eval_workers,
                          pin_memory=torch.cuda.is_available(), persistent_workers=eval_workers > 0),
        "test": DataLoader(datasets["test"], batch_size=batch_size, shuffle=False, num_workers=eval_workers,
                           pin_memory=torch.cuda.is_available(), persistent_workers=eval_workers > 0),
    }
    return loaders, datasets


def limit_loader(loader, limit, seed):
    if limit is None or limit >= len(loader.dataset):
        return loader
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(loader.dataset), generator=generator)[:limit].tolist()
    subset = Subset(loader.dataset, indices)
    return DataLoader(subset, batch_size=loader.batch_size, shuffle=False,
                      num_workers=loader.num_workers, pin_memory=loader.pin_memory)


def run_epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = category_loss_sum = attribute_loss_sum = 0.0
    y_true, y_pred, a_true, a_pred, a_known = [], [], [], [], []
    with torch.set_grad_enabled(training):
        for images, categories, attributes, mask in batches:
            images, categories = images.to(device), categories.to(device)
            attributes, mask = attributes.to(device), mask.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            category_logits, attribute_logits = model(images)
            loss, cat_loss, attr_loss = multitask_loss(category_logits, attribute_logits, categories, attributes, mask)
            if training:
                loss.backward()
                optimizer.step()
            size = len(categories)
            total_loss += loss.item() * size
            category_loss_sum += cat_loss.item() * size
            attribute_loss_sum += attr_loss.item() * size
            y_true.extend(categories.cpu().tolist())
            y_pred.extend(category_logits.argmax(1).cpu().tolist())
            a_true.append(attributes.cpu().numpy())
            a_pred.append((attribute_logits.sigmoid() >= .5).cpu().numpy())
            a_known.append(mask.cpu().numpy())
    import numpy as np
    true, pred, known = np.concatenate(a_true), np.concatenate(a_pred), np.concatenate(a_known)
    true = true.astype(bool)
    pred = pred.astype(bool)
    known = known.astype(bool)
    tp = np.logical_and(np.logical_and(true, pred), known).sum(axis=0, dtype=np.int64)
    fp = np.logical_and(np.logical_and(~true, pred), known).sum(axis=0, dtype=np.int64)
    fn = np.logical_and(np.logical_and(true, ~pred), known).sum(axis=0, dtype=np.int64)
    micro_denominator = 2 * tp.sum() + fp.sum() + fn.sum()
    per_attribute_denominator = 2 * tp + fp + fn
    per_attribute_f1 = np.divide(2 * tp, per_attribute_denominator,
                                 out=np.zeros_like(tp, dtype=np.float64),
                                 where=per_attribute_denominator > 0)
    return {"loss": total_loss / len(batches.dataset), "category_loss": category_loss_sum / len(batches.dataset),
            "attribute_loss": attribute_loss_sum / len(batches.dataset), "category_accuracy": accuracy_score(y_true, y_pred),
            "category_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "attribute_micro_f1": float(2 * tp.sum() / micro_denominator) if micro_denominator else 0.0,
            "attribute_macro_f1": float(per_attribute_f1.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--model", choices=("mlp", "cnn", "resnet18"), default="resnet18")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--run-name", help="Unique artifact prefix; existing checkpoints are never replaced")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cats, attrs = annotation_metadata(DEEPFASHION_ANNOTATIONS_DIR)
    model = build_deepfashion_model(args.model, len(cats), len(attrs)).to(device)
    run_name = args.run_name or args.model
    if not all(c.isalnum() or c in "-_" for c in run_name):
        raise ValueError("run-name may contain only letters, digits, hyphens, and underscores")
    checkpoint_path = DEEPFASHION_CHECKPOINT_DIR / f"{run_name}_best.pt"
    DEEPFASHION_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    DEEPFASHION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        history_path = DEEPFASHION_RESULTS_DIR / f"{run_name}_training_history.json"
        pilot_metrics_path = DEEPFASHION_RESULTS_DIR / f"{run_name}_test_metrics.json"
        if checkpoint_path.exists() or history_path.exists() or (args.limit_test is not None and pilot_metrics_path.exists()):
            raise FileExistsError(f"Refusing to overwrite existing run artifacts for {run_name!r}")
        loaders, _ = make_loaders(args.batch_size, args.workers)
        train_loader = limit_loader(loaders["train"], args.limit_train, args.seed)
        val_loader = limit_loader(loaders["val"], args.limit_val, args.seed + 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        best, history = float("inf"), []
        for epoch in range(args.epochs):
            train_metrics = run_epoch(model, train_loader, device, optimizer)
            val_metrics = run_epoch(model, val_loader, device)
            row = {"epoch": epoch + 1, "train": train_metrics, "validation": val_metrics}
            history.append(row)
            print(f"{args.model} {epoch+1}/{args.epochs}: train loss {train_metrics['loss']:.4f}, "
                  f"val loss {val_metrics['loss']:.4f}, category acc {val_metrics['category_accuracy']:.4f}, "
                  f"category macro-F1 {val_metrics['category_macro_f1']:.4f}, attribute macro-F1 {val_metrics['attribute_macro_f1']:.4f}")
            if val_metrics["loss"] < best:
                best = val_metrics["loss"]
                torch.save({"model_name": args.model, "category_names": cats, "attribute_names": attrs,
                            "model_state_dict": model.state_dict(), "epoch": epoch + 1,
                            "validation_loss": best}, checkpoint_path)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        if args.limit_test is not None:
            model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)["model_state_dict"])
            test_loader = limit_loader(loaders["test"], args.limit_test, args.seed + 2)
            test_metrics = run_epoch(model, test_loader, device)
            metrics_path = DEEPFASHION_RESULTS_DIR / f"{run_name}_test_metrics.json"
            metrics_path.write_text(json.dumps({**test_metrics, "model": args.model, "run_name": run_name,
                                                "test_split": "official DeepFashion test partition subset",
                                                "test_samples": len(test_loader.dataset), "device": str(device),
                                                "category_count": len(cats), "attribute_count": len(attrs)}, indent=2), encoding="utf-8")
            print(f"Pilot held-out test results written to {metrics_path}")
    else:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing DeepFashion checkpoint {checkpoint_path}; run the train action first.")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        loaders, _ = make_loaders(args.batch_size, args.workers)
        test_loader = limit_loader(loaders["test"], args.limit_test, args.seed + 2)
        metrics = run_epoch(model, test_loader, device)
        out = dict(metrics)
        out.update({"model": args.model, "run_name": run_name, "checkpoint_epoch": checkpoint.get("epoch"),
                    "test_split": "official DeepFashion test partition" if args.limit_test is None else "official DeepFashion test partition subset",
                    "test_samples": len(test_loader.dataset), "device": str(device),
                    "category_count": len(cats), "attribute_count": len(attrs)})
        path = DEEPFASHION_RESULTS_DIR / f"{run_name}_test_metrics.json"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing metrics: {path}")
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
