"""Decode images consistently and group repeated or similar photographs."""

from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def decode_rgb(source: Path | BytesIO) -> Image.Image:
    with Image.open(source) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def fingerprints(image: Image.Image) -> list[tuple[int, int]]:
    """Compare whole photos, modest center crops, and horizontal flips."""
    views = [image]
    width, height = image.size
    for crop_fraction in (0.9, 0.8):
        left = int(width * (1 - crop_fraction) / 2)
        top = int(height * (1 - crop_fraction) / 2)
        views.append(image.crop((left, top, width - left, height - top)))
    views.extend(ImageOps.mirror(view) for view in views.copy())
    return [
        (int(str(imagehash.phash(view)), 16), int(str(imagehash.dhash(view)), 16))
        for view in views
    ]


@dataclass(frozen=True)
class PairIdentity:
    sample_id: str
    text_key: str
    pixel_hash: str


def group_variants(
    pairs: Sequence[PairIdentity], hashes_by_image: dict[str, list[tuple[int, int]]]
) -> dict[str, str]:
    """Group connected image variants and identical captions before splitting."""
    parents = list(range(len(pairs)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(index, other):
        first, second = sorted((find(index), find(other)))
        parents[second] = first

    first_image, first_text = {}, {}
    for index, pair in enumerate(pairs):
        join(index, first_image.setdefault(pair.pixel_hash, index))
        join(index, first_text.setdefault(pair.text_key, index))

    image_indices = list(first_image.values())
    hashes = np.array(
        [hashes_by_image[pairs[index].pixel_hash] for index in image_indices],
        dtype=np.uint64,
    )
    limits = np.array([6, 8], dtype=np.uint64)
    for index in range(1, len(hashes)):
        prior = hashes[:index]
        # Require one whole-image view to reduce incidental crop matches.
        previous_full = np.bitwise_count(prior[:, :1] ^ hashes[index])
        current_full = np.bitwise_count(prior ^ hashes[index, 0])
        matches = (
            (previous_full <= limits).all(axis=2).any(axis=1)
            | (current_full <= limits).all(axis=2).any(axis=1)
        )
        for other in np.flatnonzero(matches):
            join(image_indices[index], image_indices[int(other)])

    return {pair.sample_id: pairs[find(index)].sample_id for index, pair in enumerate(pairs)}
