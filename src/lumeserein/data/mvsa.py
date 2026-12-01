"""Pair MVSA-Single images and captions and generate a frozen manifest."""

import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from ..config import Settings
from ..constants import LABELS, LABEL_IDS, MANIFEST_VERSION, SPLITS
from ..io import new_directory, sha256_file, write_csv, write_json
from .images import IMAGE_SUFFIXES, PairIdentity, decode_rgb, fingerprints, group_variants
from .manifest import FIELDS, Sample, clean_caption


@dataclass(frozen=True)
class Pair:
    identity: PairIdentity
    image_ref: str
    image_sha256: str
    text: str
    image_label: str
    text_label: str


def load_labels(path: Path) -> dict[str, tuple[str, str]]:
    labels = {}
    with path.open(encoding="utf-8-sig") as file:
        if file.readline().strip() != "ID\ttext,image":
            raise ValueError(f"MVSA-Single 标签表头应为 ID<TAB>text,image：{path}")
        for line_number, line in enumerate(file, 2):
            if not line.strip():
                continue
            sample_id, separator, values = line.strip().partition("\t")
            sample_id = sample_id.strip()
            pair = tuple(value.strip().lower() for value in values.split(","))
            if (
                not separator
                or not sample_id.isascii()
                or not sample_id.isdecimal()
                or len(pair) != 2
                or any(value not in LABEL_IDS for value in pair)
            ):
                raise ValueError(f"{path} 第 {line_number} 行的 ID 或图文标签无效")
            if sample_id in labels:
                raise ValueError(f"标签表存在重复 ID：{sample_id}")
            labels[sample_id] = pair
    return labels


def read_caption(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    try:
        return clean_caption(raw.decode("utf-8-sig")), "utf-8"
    except UnicodeDecodeError:
        return clean_caption(raw.decode("gb18030")), "gb18030"


def collect_pairs(dataset_dir: Path, labels):
    data_dir = dataset_dir / "data"
    image_paths = {}
    for path in sorted(data_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in image_paths:
                raise ValueError(f"一个样本 ID 对应多个图像文件：{path.stem}")
            image_paths[path.stem] = path

    skipped = Counter()
    caption_encodings = Counter()
    hashes_by_image = {}
    raw_pairs = defaultdict(list)
    for sample_id, (text_label, image_label) in sorted(labels.items(), key=lambda item: int(item[0])):
        image_path = image_paths.get(sample_id)
        if image_path is None:
            skipped["missing_image"] += 1
            continue
        try:
            text, encoding = read_caption(data_dir / f"{sample_id}.txt")
        except FileNotFoundError:
            skipped["missing_text"] += 1
            continue
        except (OSError, UnicodeError):
            skipped["unreadable_text"] += 1
            continue
        caption_encodings[encoding] += 1
        if not text:
            skipped["empty_text"] += 1
            continue
        try:
            image_bytes = image_path.read_bytes()
            image = decode_rgb(BytesIO(image_bytes))
        except (OSError, Image.DecompressionBombError):
            skipped["unreadable_image"] += 1
            continue

        pixel_sha = hashlib.sha256(f"{image.width}x{image.height}:".encode("ascii"))
        pixel_sha.update(image.tobytes())
        image_key = pixel_sha.hexdigest()
        if image_key not in hashes_by_image:
            hashes_by_image[image_key] = fingerprints(image)
        text_key = text.casefold()
        raw_pairs[image_key, text_key].append(Pair(
            PairIdentity(sample_id, text_key, image_key),
            image_path.relative_to(dataset_dir).as_posix(),
            hashlib.sha256(image_bytes).hexdigest(),
            text,
            image_label,
            text_label,
        ))

    pairs = []
    for duplicates in raw_pairs.values():
        if len({(pair.image_label, pair.text_label) for pair in duplicates}) > 1:
            skipped["conflicting_duplicate_pairs"] += len(duplicates)
            continue
        pairs.append(duplicates[0])
        skipped["duplicate_pairs"] += len(duplicates) - 1
    return pairs, hashes_by_image, skipped, caption_encodings


def assign_splits(pairs: list[Pair], group_ids: dict[str, str], seed: int) -> dict[str, str]:
    labels = np.array([LABEL_IDS[pair.image_label] for pair in pairs], dtype=int)
    groups = np.array([group_ids[pair.identity.sample_id] for pair in pairs])
    groups_per_class = [len(set(groups[labels == index])) for index in range(len(LABELS))]
    if min(groups_per_class) < len(SPLITS):
        raise ValueError(f"每类至少需要三个独立组，当前为 {dict(zip(LABELS, groups_per_class))}")

    desired = np.array([0.70, 0.15, 0.15])[:, None]
    totals = np.bincount(labels, minlength=len(LABELS))
    n_folds = min(7, len(set(groups)), int(max(totals)))
    best = None
    for attempt in range(8):
        splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=(seed + attempt) % 2**32)
        folds = [held_out for _, held_out in splitter.split(labels, labels, groups)]
        counts = np.array([np.bincount(labels[fold], minlength=len(LABELS)) for fold in folds])
        for val_fold, test_fold in combinations(range(n_folds), 2):
            val_count, test_count = counts[[val_fold, test_fold]]
            split_counts = np.array([totals - val_count - test_count, val_count, test_count])
            if (split_counts == 0).any():
                continue
            distance = float(np.abs(split_counts / totals - desired).sum())
            if best is None or distance < best[0]:
                best = distance, folds[val_fold], folds[test_fold]
        if best is not None:
            break

    if best is None:
        raise ValueError("无法在保持组完整的同时让训练、验证和测试集覆盖三类")
    assignment = dict.fromkeys(groups, "train")
    for split, indices in zip(SPLITS[1:], best[1:]):
        assignment.update(dict.fromkeys(groups[indices], split))
    return assignment


def prepare(settings: Settings, output: Path) -> dict:
    with new_directory(output) as staging:
        dataset_dir = settings.dataset_dir
        annotations = load_labels(dataset_dir / "labelResultAll.txt")
        pairs, hashes, excluded, caption_encodings = collect_pairs(dataset_dir, annotations)
        group_ids = group_variants([pair.identity for pair in pairs], hashes)
        eligible = [pair for pair in pairs if pair.text_label == pair.image_label]
        assignments = assign_splits(eligible, group_ids, settings.split_seed)

        rows = []
        for pair in pairs:
            sample_id = pair.identity.sample_id
            group_id = group_ids[sample_id]
            agrees = pair.text_label == pair.image_label
            rows.append(Sample(
                sample_id, group_id, "MVSA-Single", settings.rights_id,
                assignments[group_id] if agrees else "challenge",
                pair.image_ref, pair.image_sha256, pair.text, pair.image_label, pair.text_label,
                pair.image_label if agrees else "",
            ))
        manifest = staging / "manifest.csv"
        write_csv(manifest, FIELDS, (asdict(row) for row in rows if row.label))
        write_csv(
            staging / "challenge.csv",
            (*FIELDS, "related_split"),
            ({**asdict(row), "related_split": assignments.get(row.group_id, "")} for row in rows if not row.label),
        )

        original_table = Counter(annotations.values())
        usable_table = Counter((pair.text_label, pair.image_label) for pair in pairs)
        summary = {}
        for split in SPLITS:
            samples = [row for row in rows if row.split == split]
            counts = Counter(row.label for row in samples)
            summary[split] = {
                "samples": len(samples),
                "groups": len({row.group_id for row in samples}),
                "class_counts": {name: counts[name] for name in LABELS},
            }
        report = {
            "manifest_version": MANIFEST_VERSION,
            "manifest_sha256": sha256_file(manifest),
            "dataset": "MVSA-Single",
            "split_seed": settings.split_seed,
            "label_order": list(LABELS),
            "target_rule": "text_label == image_label",
            "annotations": len(annotations),
            "usable_pairs": len(pairs),
            "supervised_pairs": len(eligible),
            "challenge_pairs": len(pairs) - len(eligible),
            "supervised_fraction_of_usable": len(eligible) / len(pairs),
            "supervised_fraction_of_annotations": len(eligible) / len(annotations),
            "excluded_from_supervision": len(annotations) - len(eligible),
            "unusable": {reason: count for reason, count in sorted(excluded.items()) if count},
            "caption_encodings": dict(sorted(caption_encodings.items())),
            "raw_text_by_image": [[original_table[text, image] for image in LABELS] for text in LABELS],
            "usable_text_by_image": [[usable_table[text, image] for image in LABELS] for text in LABELS],
            "splits": summary,
        }
        write_json(staging / "data_report.json", report)
    return report
