"""Export one Fashion-MNIST test sample as sample_input.json for demos.

Usage: python scripts/make_sample.py [index]   (default index 0)
The JSON holds the 784 raw pixel values (0-255) plus the true label.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ayn.data import LABELS, ROOT, load_fashion_mnist  # noqa: E402


def main(index: int = 0) -> Path:
    _, _, X_test, y_test = load_fashion_mnist()
    pixels = [int(round(float(v) * 255)) for v in X_test[index]]
    payload = {
        "true_label": LABELS[int(y_test[index])],
        "class_index": int(y_test[index]),
        "pixels": pixels,
    }
    out = ROOT / "sample_input.json"
    out.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"wrote {out} (true label: {payload['true_label']})")
    return out


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
