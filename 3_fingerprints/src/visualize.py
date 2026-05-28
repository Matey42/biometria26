"""Rendering helpers: skeleton overlays, minutiae markers, comparison figures."""
from __future__ import annotations

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# BGR colours
_RED = (0, 0, 255)      # ridge endings
_GREEN = (0, 200, 0)    # bifurcations


def to_bgr(gray: np.ndarray) -> np.ndarray:
    g = cv2.normalize(gray.astype(np.float64), None, 0, 255,
                      cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def skeleton_overlay(gray: np.ndarray, skel: np.ndarray,
                     color=(0, 165, 255)) -> np.ndarray:
    """Faded grayscale background with the skeleton drawn on top."""
    bg = to_bgr(gray)
    bg = (bg * 0.45).astype(np.uint8)
    bg[skel > 0] = color
    return bg


def mark_minutiae(base_bgr: np.ndarray, endings: np.ndarray,
                  bifurcations: np.ndarray, radius: int = 4) -> np.ndarray:
    img = base_bgr.copy()
    for y, x in np.asarray(endings).reshape(-1, 2):
        cv2.circle(img, (int(x), int(y)), radius, _RED, 1, cv2.LINE_AA)
    for y, x in np.asarray(bifurcations).reshape(-1, 2):
        cv2.rectangle(img, (int(x) - radius, int(y) - radius),
                      (int(x) + radius, int(y) + radius), _GREEN, 1)
    return img


def comparison_figure(gray, binary, results: dict, out_path: str, title: str):
    """results: name -> dict(skel, endings, bifurcations).

    Top row: original + binary; following: each thinning method's minutiae view.
    """
    names = list(results)
    n = len(names)
    cols = 2 + n
    fig, ax = plt.subplots(1, cols, figsize=(4 * cols, 4.2))

    ax[0].imshow(gray, cmap="gray"); ax[0].set_title("original")
    ax[1].imshow(binary, cmap="gray"); ax[1].set_title("enhanced binary")

    for i, name in enumerate(names):
        r = results[name]
        view = mark_minutiae(skeleton_overlay(gray, r["skel"]),
                             r["endings"], r["bifurcations"])
        ax[2 + i].imshow(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
        ax[2 + i].set_title(f"{name}\nend={len(r['endings'])} "
                            f"bif={len(r['bifurcations'])}")
    for a in ax:
        a.axis("off")
    fig.suptitle(title + "   (red O = ending,  green [] = bifurcation)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def stages_figure(dbg: dict, mask, binary, out_path: str, title: str):
    """Show enhancement stages for the report."""
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
    ax[0].imshow(dbg.get("normalized"), cmap="gray"); ax[0].set_title("normalized")
    if "enhanced" in dbg:
        ax[1].imshow(dbg["enhanced"], cmap="gray"); ax[1].set_title("Gabor enhanced")
    else:
        ax[1].axis("off")
    ax[2].imshow(mask, cmap="gray"); ax[2].set_title("segmentation mask")
    ax[3].imshow(binary, cmap="gray"); ax[3].set_title("binary ridges")
    for a in ax:
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
