"""Command-line entry points for preparation, training, evaluation, and prediction."""

import argparse
import json
from pathlib import Path

from .config import DEVICES

DEFAULT_CONFIG = Path("configs/phase1.toml")
DEFAULT_MANIFEST = Path("data/manifests/mvsa_single_v1")
DEFAULT_RUN = Path("runs/phase1")
DEFAULT_REPORT = Path("reports/phase1")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lumeserein", description="图文情感三分类")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="准备 MVSA-Single 清单与划分")
    train_parser = commands.add_parser("train", help="训练单模态分类器和融合权重")
    eval_parser = commands.add_parser("evaluate", help="评估留出的测试集")
    predict_parser = commands.add_parser("predict", help="给一张图片和一段配文判定情感")

    for command in (prepare_parser, train_parser, eval_parser):
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    for command in (train_parser, eval_parser):
        command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    for command in (eval_parser, predict_parser):
        command.add_argument("--run", type=Path, default=DEFAULT_RUN)
    prepare_parser.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    train_parser.add_argument("--output", type=Path, default=DEFAULT_RUN)
    train_parser.add_argument("--seed", type=int, action="append", help="指定训练种子，可传多次")
    eval_parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    eval_parser.add_argument("--shuffle-seed", type=int, default=42)
    predict_parser.add_argument("--image", type=Path, required=True)
    predict_parser.add_argument("--text", required=True)
    predict_parser.add_argument("--device", choices=DEVICES, default="auto")
    predict_parser.add_argument("--seed", type=int, help="默认使用验证集选出的模型")
    args = parser.parse_args(argv)

    try:
        if args.command == "prepare":
            from .config import load_settings
            from .data.mvsa import prepare

            report = prepare(load_settings(args.config), args.output)
            result = {"output": str(args.output), **report["splits"]}
        elif args.command == "train":
            from .training import train

            seeds = tuple(args.seed) if args.seed is not None else None
            run = train(args.config, args.manifest, args.output, seeds=seeds)
            result = {"output": str(args.output), "default_seed": run["default_seed"]}
        elif args.command == "evaluate":
            from .evaluation import evaluate

            report = evaluate(args.config, args.manifest, args.run, args.output, shuffle_seed=args.shuffle_seed)
            result = {"output": str(args.output), **report["summary"]}
        else:
            from .prediction import Predictor

            result = Predictor(args.run, device=args.device, seed=args.seed).predict(args.image, args.text)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"lumeserein: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
