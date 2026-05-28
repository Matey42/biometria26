"""Synthetic fingerprint generators -- only for testing/demoing the pipeline.

Real images dropped into ``images/`` always take precedence; these exist so the
full chain (enhancement -> thinning -> repair -> minutiae) can be exercised and
the report figures produced without a real scan.

Two patterns:
  * ``whorl``   -- concentric loop/whorl (clean continuous ridges);
  * ``grating`` -- curved parallel ridges with phase *dislocations*; each 2*pi
                   dislocation injects a genuine minutia at a known location,
                   so the minutiae stage has something real to find.
"""
from __future__ import annotations

import os

import cv2
import numpy as np


def whorl(size: int = 320, ridge_period: float = 9.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    xc, yc = x - size / 2.0, y - size / 2.0
    r = np.hypot(xc, yc)
    theta = np.arctan2(yc, xc)
    phase = (r / ridge_period) * 2 * np.pi + 2.5 * np.sin(theta) + 0.6 * theta
    img = 0.5 + 0.5 * np.cos(phase)
    fp = np.clip((0.42 * size - r) / 25.0, 0.0, 1.0)
    img = img * fp + (1 - fp) * 0.5
    img = np.clip(img + rng.normal(0, 0.04, img.shape), 0, 1)
    return (255 * (1 - img)).astype(np.uint8)


def grating(size: int = 300, ridge_period: float = 10.0,
            n_minutiae: int = 16, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    phase = 2 * np.pi * (x / ridge_period + 0.06 * np.sin(2 * np.pi * y / 120.0))
    cores = rng.integers(45, size - 45, size=(n_minutiae, 2))
    signs = rng.choice([-1, 1], size=n_minutiae)
    for (cy, cx), s in zip(cores, signs):
        phase += s * np.arctan2(y - cy, x - cx)
    img = 0.5 + 0.5 * np.cos(phase)
    r = np.hypot(x - size / 2.0, y - size / 2.0)
    fp = np.clip((0.46 * size - r) / 20.0, 0.0, 1.0)
    img = img * fp + (1 - fp) * 0.5
    img = np.clip(img + rng.normal(0, 0.03, img.shape), 0, 1)
    return (255 * (1 - img)).astype(np.uint8)


def write_demo(out_dir: str) -> list[str]:
    """Write the demo images and return their paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, gen in (("demo_whorl.png", whorl), ("demo_grating.png", grating)):
        p = os.path.join(out_dir, name)
        cv2.imwrite(p, gen())
        paths.append(p)
    return paths


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    for p in write_demo(os.path.join(here, "..", "demo")):
        print("wrote", os.path.abspath(p))
