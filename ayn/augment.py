"""Simple numpy augmentation: small translations and Gaussian noise."""
import numpy as np


def shift_image(image, dx, dy):
    """Shift a 28x28 image by (dx, dy) pixels, filling exposed edges with 0."""
    img = np.asarray(image, dtype=np.float32).reshape(28, 28)
    out = np.zeros_like(img)
    src_x = slice(max(0, -dx), 28 - max(0, dx))
    dst_x = slice(max(0, dx), 28 - max(0, -dx))
    src_y = slice(max(0, -dy), 28 - max(0, dy))
    dst_y = slice(max(0, dy), 28 - max(0, -dy))
    out[dst_y, dst_x] = img[src_y, src_x]
    return out.reshape(-1)


def augment_batch(X, seed=42, max_shift=2, noise_sigma=0.05):
    """Return an augmented copy: random shift in [-2, 2] px + Gaussian noise.

    Input pixels are expected in [0, 1]; the output is clipped to [0, 1]
    and keeps the same shape.
    """
    X = np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)
    augmented = np.empty_like(X)
    for i in range(len(X)):
        dx = int(rng.integers(-max_shift, max_shift + 1))
        dy = int(rng.integers(-max_shift, max_shift + 1))
        augmented[i] = shift_image(X[i], dx, dy)
    augmented += rng.normal(0.0, noise_sigma, size=augmented.shape).astype(np.float32)
    return np.clip(augmented, 0.0, 1.0)
