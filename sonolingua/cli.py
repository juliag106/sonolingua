"""Command-line interface for SonoLingua.

Subcommands:
  caption   describe a single wav file
  scene     zero-shot scene tags for a wav file
  info      print resolved configuration
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from sonolingua._version import __version__
from sonolingua.config import SonoLinguaConfig
from sonolingua.data.audio_io import read_wav
from sonolingua.exceptions import AudioIOError
from sonolingua.pipeline import SonoLingua


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sonolingua", description="声学理解命令行工具")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    p_caption = sub.add_parser("caption", help="为音频生成一句描述")
    p_caption.add_argument("audio", help="输入 wav 文件路径")
    p_caption.add_argument("--context", default=None, help="可选的提示上下文")

    p_scene = sub.add_parser("scene", help="零样本声学场景标注")
    p_scene.add_argument("audio", help="输入 wav 文件路径")
    p_scene.add_argument("--top-n", type=int, default=3)

    sub.add_parser("info", help="打印当前配置")
    return parser


def _load_signal(path: str) -> np.ndarray:
    signal, _ = read_wav(path)
    return signal


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        cfg = SonoLinguaConfig()
        print(f"sonolingua {__version__}")
        print(f"encoder: {cfg.encoder.name} (dim={cfg.encoder.embed_dim})")
        print(f"sample_rate: {cfg.features.sample_rate}, n_mels: {cfg.features.n_mels}")
        return 0

    if args.command == "caption":
        model = SonoLingua()
        try:
            signal = _load_signal(args.audio)
        except AudioIOError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(model.caption(signal, context=args.context))
        return 0

    if args.command == "scene":
        model = SonoLingua()
        try:
            signal = _load_signal(args.audio)
        except AudioIOError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        for score in model.tag_scene(signal, top_n=args.top_n):
            print(f"{score.probability:.3f}\t{score.label}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
