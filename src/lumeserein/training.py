"""Train the phase-one baselines and select fusion using validation data."""

from pathlib import Path
from shutil import copyfile
from time import perf_counter

import joblib
import numpy as np
import sklearn
import torch
import torchvision
from PIL import __version__ as pillow_version

from .config import load_settings
from .constants import LABELS, LABEL_IDS, RUN_VERSION
from .data.manifest import load_manifest
from .io import new_directory, write_json
from .metrics import CLASS_IDS, macro_f1
from .models.sentiment import fit_image_head, image_probabilities, make_text_model, select_weight
from .models.vision import ENCODER_ID, ImageEncoder, cached_features, resolve_device


def train(
    config: Path, manifest: Path, output: Path, *, seeds: tuple[int, ...] | None = None,
) -> dict:
    settings = load_settings(config)
    seeds = settings.seeds if seeds is None else seeds
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("训练种子必须是互异的 0 到 2**32-1 的整数")

    with new_directory(output) as staging:
        splits, manifest_digest = load_manifest(manifest)
        train_rows, val_rows = splits["train"], splits["val"]
        train_targets = np.array([LABEL_IDS[row.label] for row in train_rows])
        val_targets = np.array([LABEL_IDS[row.label] for row in val_rows])
        encoder = ImageEncoder(resolve_device(settings.device))

        started = perf_counter()
        print(f"读取训练集和验证集图像特征，设备 {encoder.device}", flush=True)
        train_features, val_features = (
            cached_features(rows, settings.dataset_dir, settings.cache_dir, encoder, settings.batch_size)
            for rows in (train_rows, val_rows)
        )
        feature_seconds = perf_counter() - started

        started = perf_counter()
        text_model = make_text_model(settings.text_max_features)
        text_model.fit([row.text for row in train_rows], train_targets)
        if not np.array_equal(text_model.classes_, CLASS_IDS):
            raise ValueError("训练得到的文本模型类别顺序异常")
        val_text = text_model.predict_proba([row.text for row in val_rows])
        text_seconds = perf_counter() - started
        joblib.dump(text_model, staging / "text.joblib")

        models = {}
        for seed in seeds:
            started = perf_counter()
            head, history = fit_image_head(
                train_features, train_targets, val_features, val_targets,
                seed=seed, epochs=settings.image_epochs, learning_rate=settings.image_learning_rate,
                batch_size=settings.batch_size,
            )
            val_image = image_probabilities(head, val_features)
            weight, scores = select_weight(val_targets, val_text, val_image, settings.image_weights)
            best_epoch = max(history, key=lambda row: row["val_macro_f1"])
            seed_dir = staging / f"seed-{seed}"
            seed_dir.mkdir()
            torch.save(head.state_dict(), seed_dir / "image_head.pt")
            models[str(seed)] = {
                "image_weight": weight,
                "best_image_epoch": best_epoch["epoch"],
                "val_image_macro_f1": best_epoch["val_macro_f1"],
                "val_equal_fusion_macro_f1": next(row["val_macro_f1"] for row in scores if row["image_weight"] == 0.5),
                "val_fusion_macro_f1": next(row["val_macro_f1"] for row in scores if row["image_weight"] == weight),
                "fusion_candidates": scores,
                "image_history": history,
                "image_trainable_parameters": sum(parameter.numel() for parameter in head.parameters()),
                "seconds": perf_counter() - started,
            }
            print(f"种子 {seed}，最佳图像轮次 {best_epoch['epoch']}，融合图像权重 {weight:g}", flush=True)

        default_seed = max(seeds, key=lambda seed: (models[str(seed)]["val_fusion_macro_f1"], -seed))
        run = {
            "run_version": RUN_VERSION,
            "label_order": list(LABELS),
            "manifest_sha256": manifest_digest,
            "data": {
                split: {"samples": len(rows), "groups": len({row.group_id for row in rows})}
                for split, rows in splits.items()
            },
            "image_encoder": ENCODER_ID,
            "image_size": encoder.transform.crop_size,
            "feature_device": str(encoder.device),
            "feature_seconds": feature_seconds,
            "text_model": "character TF-IDF (1–5 grams) + multinomial logistic regression",
            "text_trainable_parameters": int(
                text_model[-1].coef_.size + text_model[-1].intercept_.size
            ),
            "text_seconds": text_seconds,
            "val_text_macro_f1": macro_f1(val_targets, val_text),
            "majority_label_id": int(np.bincount(train_targets, minlength=len(LABELS)).argmax()),
            "default_seed": default_seed,
            "models": models,
            "versions": {
                "torch": str(torch.__version__),
                "torchvision": torchvision.__version__,
                "Pillow": pillow_version,
                "scikit-learn": sklearn.__version__,
            },
        }
        copyfile(config, staging / "config.toml")
        write_json(staging / "run.json", run)
    return run
