"""Score the held-out test set, test image pairing, and export error examples."""

from pathlib import Path

import numpy as np

from .config import load_settings
from .constants import LABELS, LABEL_IDS
from .data.manifest import load_manifest
from .io import new_directory, sha256_file, write_csv, write_json
from .metrics import classification_metrics
from .models.sentiment import fuse, load_model, load_run
from .models.vision import ImageEncoder, cached_features, resolve_device


def shuffled_indices(size: int, seed: int) -> np.ndarray:
    """Apply a seeded cyclic permutation with no sample left in its original slot."""
    if size < 2:
        raise ValueError("打乱图文配对至少需要两个样本")
    order = np.random.default_rng(seed).permutation(size)
    indices = np.empty_like(order)
    indices[order] = np.roll(order, 1)
    return indices


def evaluate(config: Path, manifest: Path, run_dir: Path, output: Path, *, shuffle_seed: int = 42) -> dict:
    settings = load_settings(config)
    run = load_run(run_dir)
    with new_directory(output) as staging:
        splits, digest = load_manifest(manifest)
        if run["manifest_sha256"] != digest:
            raise ValueError("评估清单与训练使用的清单不同")
        rows = splits["test"]
        targets = np.array([LABEL_IDS[row.label] for row in rows])
        encoder = ImageEncoder(resolve_device(settings.device))
        print(f"读取留出测试集图像特征，设备 {encoder.device}", flush=True)
        features = cached_features(rows, settings.dataset_dir, settings.cache_dir, encoder, settings.batch_size)
        majority = np.zeros((len(rows), len(LABELS)))
        majority[:, run["majority_label_id"]] = 1
        shuffle = shuffled_indices(len(rows), shuffle_seed)
        group_ids = np.array([row.group_id for row in rows])
        captions = [row.text for row in rows]

        comparisons, errors, detailed = [], [], {}
        for seed in map(int, run["models"]):
            model = load_model(run_dir, run, seed)
            text, image, fused = model.probabilities(captions, features)
            methods = {
                "majority": majority,
                "text": text,
                "image": image,
                "fusion_equal": fuse(text, image, 0.5),
                "fusion_tuned": fused,
                "fusion_shuffled_images": fuse(text, image[shuffle], model.image_weight),
            }
            metrics = {method: classification_metrics(targets, scores) for method, scores in methods.items()}
            detailed[str(seed)] = metrics
            for method, result in metrics.items():
                comparisons.append({
                    "seed": seed,
                    "model": method,
                    "macro_f1": result["macro_f1"],
                    "accuracy": result["accuracy"],
                    **{f"recall_{label}": result["per_class"][label]["recall"] for label in LABELS},
                    **{f"support_{label}": result["per_class"][label]["support"] for label in LABELS},
                })
            if seed == run["default_seed"]:
                for index, prediction in enumerate(fused.argmax(axis=1)):
                    if prediction == targets[index]:
                        continue
                    row = rows[index]
                    errors.append({
                        "sample_id": row.sample_id,
                        "group_id": row.group_id,
                        "image_ref": row.image_ref,
                        "text": row.text,
                        "target": row.label,
                        "prediction": LABELS[prediction],
                        "probability": float(fused[index, prediction]),
                        "text_prediction": LABELS[text[index].argmax()],
                        "image_prediction": LABELS[image[index].argmax()],
                        "review_category": "",
                    })

        summary = {}
        for method in next(iter(detailed.values())):
            scores = [result[method]["macro_f1"] for result in detailed.values()]
            summary[method] = {"macro_f1_mean": float(np.mean(scores)), "macro_f1_std": float(np.std(scores))}
        result = {
            "manifest_sha256": digest,
            "run_sha256": sha256_file(run_dir / "run.json"),
            "label_order": list(LABELS),
            "test_samples": len(rows),
            "test_groups": len(set(group_ids)),
            "default_seed": run["default_seed"],
            "default_seed_recall_gain_over_best_unimodal": {
                label: detailed[str(run["default_seed"])]["fusion_tuned"]["per_class"][label]["recall"]
                - max(
                    detailed[str(run["default_seed"])][method]["per_class"][label]["recall"]
                    for method in ("text", "image")
                )
                for label in LABELS
            },
            "shuffle_seed": shuffle_seed,
            "shuffled_images_from_other_groups": float((group_ids != group_ids[shuffle]).mean()),
            "summary": summary,
            "seeds": detailed,
        }
        write_json(staging / "metrics.json", result)
        write_csv(staging / "comparison.csv", tuple(comparisons[0]), comparisons)
        write_csv(
            staging / "errors.csv",
            ("sample_id", "group_id", "image_ref", "text", "target", "prediction", "probability",
             "text_prediction", "image_prediction", "review_category"),
            sorted(errors, key=lambda error: -error["probability"]),
        )
    return result
