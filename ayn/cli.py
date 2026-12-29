"""Command line interface: `python -m ayn train|predict|serve`."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .predict import pixels_from_image, predict_pixels


def _load_pixels(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload["pixels"] if isinstance(payload, dict) else payload
    if suffix == ".npy":
        return np.load(path).reshape(-1)
    if suffix in {".csv", ".txt"}:
        return np.loadtxt(path, delimiter=",").reshape(-1)
    return pixels_from_image(path)  # png/jpg/etc. via Pillow


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="ayn", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="download data, train, write reports")
    predict_parser = sub.add_parser(
        "predict", help="classify an image / .npy / .csv / .json pixel file")
    predict_parser.add_argument("file")
    serve_parser = sub.add_parser("serve", help="start the HTTP API")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.command == "train":
        from .model import train
        print(json.dumps(train(), indent=2))
        return 0
    if args.command == "serve":
        from .api import serve
        serve(args.host, args.port)
        return 0
    try:
        result = predict_pixels(_load_pixels(args.file))
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
