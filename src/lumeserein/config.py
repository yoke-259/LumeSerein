"""Load and validate the phase-one experiment settings."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEVICES = ("auto", "cpu", "cuda", "mps")


@dataclass(frozen=True)
class Settings:
    dataset_dir: Path
    split_seed: int
    rights_id: str
    cache_dir: Path
    device: str
    batch_size: int
    seeds: tuple[int, ...]
    image_epochs: int
    image_learning_rate: float
    text_max_features: int
    image_weights: tuple[float, ...]


def load_settings(path: Path) -> Settings:
    with path.open("rb") as file:
        config = tomllib.load(file)
    try:
        data, vision, training = (config[key] for key in ("data", "vision", "training"))
        settings = Settings(
            dataset_dir=Path(data["dataset_dir"]),
            split_seed=data["split_seed"],
            rights_id=data["rights_id"],
            cache_dir=Path(vision["cache_dir"]),
            device=vision["device"],
            batch_size=vision["batch_size"],
            seeds=tuple(training["seeds"]),
            image_epochs=training["image_epochs"],
            image_learning_rate=training["image_learning_rate"],
            text_max_features=training["text_max_features"],
            image_weights=tuple(training["image_weights"]),
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"配置文件字段不完整或类型错误：{path} ({error})") from error

    if not isinstance(settings.rights_id, str) or not settings.rights_id.strip():
        raise ValueError("data.rights_id 需要填写来源或授权记录的本地编号")
    if settings.device not in DEVICES:
        raise ValueError(f"vision.device 可选：{', '.join(DEVICES)}")
    for field in ("batch_size", "image_epochs", "text_max_features"):
        value = getattr(settings, field)
        if type(value) is not int or value < 1:
            raise ValueError(f"{field} 必须为正整数")
    seeds = (settings.split_seed, *settings.seeds)
    if not settings.seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("随机种子必须为 0 到 2**32-1 的整数，且至少提供一个训练种子")
    if len(set(settings.seeds)) != len(settings.seeds):
        raise ValueError("training.seeds 中的种子必须各不相同")
    lr = settings.image_learning_rate
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("training.image_learning_rate 必须为有限正数")
    weights = settings.image_weights
    if (
        not weights
        or any(type(weight) not in (int, float) or not 0 < weight < 1 for weight in weights)
        or 0.5 not in weights
        or len(set(weights)) != len(weights)
    ):
        raise ValueError("training.image_weights 必须包含 0.5，且各值互异并介于 0 和 1 之间")
    return settings
