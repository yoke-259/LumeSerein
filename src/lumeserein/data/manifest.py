"""Represent and check a frozen set of paired train, validation, and test rows."""

import csv
import re
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath, PureWindowsPath

from ..constants import LABEL_IDS, MANIFEST_VERSION, SPLITS
from ..io import read_json, sha256_file


def clean_caption(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class Sample:
    sample_id: str
    group_id: str
    source: str
    rights_id: str
    split: str
    image_ref: str
    image_sha256: str
    text: str
    image_label: str
    text_label: str
    label: str

    def image_path(self, dataset_dir: Path) -> Path:
        return dataset_dir / self.image_ref


FIELDS = tuple(field.name for field in fields(Sample))


def load_manifest(directory: Path) -> tuple[dict[str, list[Sample]], str]:
    report = read_json(directory / "data_report.json")
    if report.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(f"不支持的数据清单版本：{directory}")
    path = directory / "manifest.csv"
    digest = sha256_file(path)
    if report.get("manifest_sha256") != digest:
        raise ValueError("manifest.csv 与数据报告中的 SHA-256 不匹配，请重新生成清单")

    splits = {split: [] for split in SPLITS}
    sample_ids = set()
    group_splits, image_splits, caption_splits = {}, {}, {}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"清单字段无效：{path}")
        for row in reader:
            if None in row or not all(row.values()):
                raise ValueError(f"清单第 {reader.line_num} 行有多余或空字段")
            sample = Sample(**row)
            if sample.split not in splits or sample.sample_id in sample_ids:
                raise ValueError(f"清单中存在无效的划分或重复 ID：{sample.sample_id}")
            if sample.label not in LABEL_IDS or sample.label != sample.image_label or sample.label != sample.text_label:
                raise ValueError(f"监督样本的图文标签必须一致：{sample.sample_id}")
            image_path = PurePosixPath(sample.image_ref)
            windows_path = PureWindowsPath(sample.image_ref)
            if (
                image_path.is_absolute()
                or windows_path.anchor
                or ".." in image_path.parts
                or ".." in windows_path.parts
                or "\\" in sample.image_ref
                or not re.fullmatch(r"[a-f0-9]{64}", sample.image_sha256)
                or not clean_caption(sample.text)
            ):
                raise ValueError(f"清单中的图像引用、哈希或配文无效：{sample.sample_id}")
            for seen, key in (
                (group_splits, sample.group_id),
                (image_splits, sample.image_sha256),
                (caption_splits, clean_caption(sample.text).casefold()),
            ):
                if seen.setdefault(key, sample.split) != sample.split:
                    raise ValueError(f"相关样本跨越了数据划分：{sample.sample_id}")
            sample_ids.add(sample.sample_id)
            splits[sample.split].append(sample)

    for split, samples in splits.items():
        if {sample.label for sample in samples} != LABEL_IDS.keys():
            raise ValueError(f"{split} 划分必须覆盖全部三类")
    return splits, digest
