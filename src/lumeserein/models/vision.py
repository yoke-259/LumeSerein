"""Extract and cache frozen 512-dimensional ResNet-18 image features."""

import hashlib
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torchvision
from PIL import __version__ as pillow_version
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from ..data.images import decode_rgb
from ..data.manifest import Sample
from ..io import sha256_file

FEATURE_SIZE = 512
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
ENCODER_ID = f"resnet18-{WEIGHTS.name}-exif-rgb-v1"


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 CUDA")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("当前 PyTorch 环境无法使用 MPS")
    return torch.device(requested)


class ImageEncoder:
    def __init__(self, device: torch.device):
        self.device = device
        self.transform = WEIGHTS.transforms()
        self.backbone = None

    @torch.inference_mode()
    def encode(
        self, paths: Sequence[Path], batch_size: int, digests: Sequence[str] | None = None
    ) -> np.ndarray:
        if self.backbone is None:
            # Parameters must be created outside inference mode by the constructor.
            with torch.inference_mode(False):
                backbone = resnet18(weights=WEIGHTS)
                backbone.fc = nn.Identity()
                self.backbone = backbone.requires_grad_(False).eval().to(self.device)
        batches = []
        for start in range(0, len(paths), batch_size):
            images = []
            for index in range(start, min(start + batch_size, len(paths))):
                path = paths[index]
                if digests is None:
                    image = decode_rgb(path)
                else:
                    content = path.read_bytes()
                    if hashlib.sha256(content).hexdigest() != digests[index]:
                        raise ValueError(f"图像内容与清单不符，请重新生成清单：{path}")
                    image = decode_rgb(BytesIO(content))
                images.append(self.transform(image))
            images = torch.stack(images).to(self.device)
            batches.append(self.backbone(images).cpu().numpy())
        return np.concatenate(batches)


def cached_features(
    samples: Sequence[Sample], dataset_dir: Path, cache_dir: Path, encoder: ImageEncoder, batch_size: int
) -> np.ndarray:
    paths = [sample.image_path(dataset_dir) for sample in samples]
    digests = [sample.image_sha256 for sample in samples]
    identity = "\n".join((
        ENCODER_ID, str(torch.__version__), torchvision.__version__, pillow_version, str(encoder.device), *digests,
    ))
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{key}.npy"
    try:
        features = np.load(cache_file, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        features = None
    if (
        isinstance(features, np.ndarray)
        and features.shape == (len(samples), FEATURE_SIZE)
        and features.dtype == np.float32
        and np.isfinite(features).all()
    ):
        for path, digest in zip(paths, digests):
            if sha256_file(path) != digest:
                raise ValueError(f"图像内容与清单不符，请重新生成清单：{path}")
        return features

    features = encoder.encode(paths, batch_size, digests)
    if features.shape != (len(samples), FEATURE_SIZE) or not np.isfinite(features).all():
        raise ValueError("ResNet-18 返回了无效的图像特征")
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=cache_dir, suffix=".npy", delete=False) as file:
            temporary = Path(file.name)
            np.save(file, features, allow_pickle=False)
        temporary.replace(cache_file)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return features
