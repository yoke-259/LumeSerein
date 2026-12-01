"""Load a trained run and predict sentiment for an image and caption."""

from pathlib import Path

from .constants import LABELS, LABEL_ZH
from .data.manifest import clean_caption
from .models.sentiment import load_model, load_run
from .models.vision import ImageEncoder, resolve_device


class Predictor:
    def __init__(self, run_dir: Path, *, device: str = "auto", seed: int | None = None):
        run = load_run(run_dir)
        self.seed = run["default_seed"] if seed is None else seed
        self.model = load_model(run_dir, run, self.seed)
        self.encoder = ImageEncoder(resolve_device(device))

    def predict(self, image: Path, caption: str) -> dict:
        caption = clean_caption(caption)
        if not caption:
            raise ValueError("请输入非空配文")
        features = self.encoder.encode([image], batch_size=1)
        _, _, fused = self.model.probabilities([caption], features)
        probabilities = fused[0]
        label = LABELS[probabilities.argmax()]
        return {
            "label": label,
            "sentiment": LABEL_ZH[label],
            "probabilities": {LABEL_ZH[name]: float(score) for name, score in zip(LABELS, probabilities)},
            "image_weight": self.model.image_weight,
            "seed": self.seed,
        }
