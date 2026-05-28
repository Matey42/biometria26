"""Fingerprint pre-processing.

Goal: turn a raw grayscale fingerprint into a clean *binary* ridge map
(ridges = 1, valleys/background = 0) plus a segmentation mask of the
fingerprint region. This is the input that both thinning algorithms operate on.

Pipeline (classic Hong et al. 1998 enhancement):
    normalize -> orientation field -> ridge frequency -> Gabor enhancement
    -> binarize -> segment

The enhancement step matters: thinning a noisy binary image produces a
skeleton full of false branches, so the comparison of thinning algorithms is
only meaningful on a reasonably clean ridge map.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def read_gray(path: str) -> np.ndarray:
    """Read an image as float64 grayscale."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img.astype(np.float64)


def resize_max(img: np.ndarray, max_side: int = 400) -> np.ndarray:
    """Downscale so the longest side is at most ``max_side`` (keeps runtime sane)."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return img


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def normalize(img: np.ndarray, m0: float = 100.0, v0: float = 100.0) -> np.ndarray:
    """Normalise to target mean ``m0`` and variance ``v0`` (Hong et al.)."""
    m = img.mean()
    v = img.var()
    if v < 1e-6:
        return np.full_like(img, m0)
    delta = np.sqrt(v0 * (img - m) ** 2 / v)
    return np.where(img > m, m0 + delta, m0 - delta)


# --------------------------------------------------------------------------- #
# Segmentation (fingerprint region vs background)
# --------------------------------------------------------------------------- #
def segment(img: np.ndarray, block: int = 16, erode: int | None = None) -> np.ndarray:
    """Segmentation mask of the ridged region (block-std + Otsu + border trim).

    Ridges produce high local standard deviation; smooth background *and*
    over-exposed / washed-out areas produce low std. The earlier relative
    threshold (``var > 0.1 * var.mean()``) let those low-contrast background
    blocks through, and the Gabor filter then synthesised ridge-like lines
    inside them (false papillary ridges at the edges and in bright corners).

    Two changes fix that:
      * the std map is split with **Otsu's threshold** -- data-driven, with no
        magic constant, it separates the bimodal background/fingerprint std
        distribution and rejects washed-out regions (low std);
      * the mask border is **eroded inward** by ~half a ridge period: the
        outermost ridge band has no valid neighbouring ridges, so the oriented
        Gabor filter would otherwise invent structure right at the edge.
    """
    if erode is None:
        erode = block // 2
    g = (img - img.min()) / (img.max() - img.min() + 1e-9)
    mean = ndimage.uniform_filter(g, block)
    var = np.clip(ndimage.uniform_filter(g * g, block) - mean * mean, 0, None)
    std = np.sqrt(var)

    # Otsu on the std map -> automatic background / fingerprint split
    s8 = cv2.normalize(std, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    t, _ = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = s8 >= max(int(t), 1)

    se = np.ones((block, block), dtype=bool)
    mask = ndimage.binary_opening(mask, se)
    mask = ndimage.binary_closing(mask, se)
    mask = ndimage.binary_fill_holes(mask)
    # keep only the largest connected region
    lbl, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1))
        mask = lbl == (1 + int(np.argmax(sizes)))
    # trim the noisy border inward (Gabor hallucinates ridges at the very edge)
    if erode > 0:
        mask = ndimage.binary_erosion(
            mask, ndimage.generate_binary_structure(2, 1), iterations=erode)
    return mask.astype(bool)


# --------------------------------------------------------------------------- #
# Ridge orientation field
# --------------------------------------------------------------------------- #
def orientation_field(img: np.ndarray, block: int = 16, smooth: float = 4.0) -> np.ndarray:
    """Gradient-based ridge orientation (radians), smoothed in the double-angle domain."""
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    gxx = ndimage.uniform_filter(gx * gx, block)
    gyy = ndimage.uniform_filter(gy * gy, block)
    gxy = ndimage.uniform_filter(gx * gy, block)

    # orientation perpendicular to the gradient -> +pi/2
    orient = 0.5 * np.arctan2(2 * gxy, gxx - gyy) + np.pi / 2

    cos2 = ndimage.gaussian_filter(np.cos(2 * orient), smooth)
    sin2 = ndimage.gaussian_filter(np.sin(2 * orient), smooth)
    return 0.5 * np.arctan2(sin2, cos2)


# --------------------------------------------------------------------------- #
# Ridge frequency
# --------------------------------------------------------------------------- #
def _block_frequency(block: np.ndarray, angle: float,
                     min_wave: int = 4, max_wave: int = 20) -> float:
    """Dominant ridge wavelength in one block, via oriented projection."""
    blk = block - block.mean()
    # rotate so ridges run vertically, then sum columns
    rot = ndimage.rotate(blk, np.degrees(angle), reshape=False, order=1, mode="nearest")
    s = blk.shape[0]
    crop = int(round(s / np.sqrt(2)))
    off = (s - crop) // 2
    rot = rot[off:off + crop, off:off + crop]
    if rot.size == 0:
        return 0.0
    proj = rot.sum(axis=0)

    # peaks of the projection = ridge crests
    peaks = np.where((proj > np.roll(proj, 1)) & (proj > np.roll(proj, -1)) &
                     (proj > proj.mean()))[0]
    if len(peaks) < 2:
        return 0.0
    wave = np.mean(np.diff(peaks))
    if wave < min_wave or wave > max_wave:
        return 0.0
    return 1.0 / wave


def ridge_frequency(img: np.ndarray, orient: np.ndarray, mask: np.ndarray,
                    block: int = 32) -> float:
    """Single representative ridge frequency (median over valid blocks)."""
    h, w = img.shape
    freqs = []
    for r in range(0, h - block, block):
        for c in range(0, w - block, block):
            if not mask[r + block // 2, c + block // 2]:
                continue
            ang = orient[r + block // 2, c + block // 2]
            f = _block_frequency(img[r:r + block, c:c + block], ang)
            if f > 0:
                freqs.append(f)
    if not freqs:
        return 1.0 / 9.0  # sensible default (~9 px ridge period)
    return float(np.median(freqs))


# --------------------------------------------------------------------------- #
# Gabor enhancement
# --------------------------------------------------------------------------- #
def gabor_enhance(img: np.ndarray, orient: np.ndarray, freq: float,
                  kx: float = 0.65, ky: float = 0.65, angle_inc: int = 3) -> np.ndarray:
    """Oriented Gabor filtering (Kovesi 'ridgefilter' style).

    A bank of Gabor kernels is pre-built at quantised orientations; each pixel
    is filtered with the kernel matching its local ridge orientation.
    """
    sigma_x = kx / freq
    sigma_y = ky / freq
    radius = int(round(3 * max(sigma_x, sigma_y)))
    x, y = np.meshgrid(np.arange(-radius, radius + 1),
                       np.arange(-radius, radius + 1))

    # reference filter: ridges vertical (modulation along x)
    ref = np.exp(-(x ** 2 / sigma_x ** 2 + y ** 2 / sigma_y ** 2) / 2.0) * \
        np.cos(2 * np.pi * freq * x)

    n_ang = 180 // angle_inc
    bank = []
    for i in range(n_ang):
        deg = -(i * angle_inc + 90)  # rotate ridges to the filter orientation
        bank.append(ndimage.rotate(ref, deg, reshape=False, order=1))

    # orientation index per pixel
    idx = np.round(np.degrees(orient) / angle_inc).astype(int) % n_ang

    out = np.zeros_like(img)
    for i in range(n_ang):
        sel = idx == i
        if not sel.any():
            continue
        filtered = ndimage.convolve(img, bank[i], mode="constant")
        out[sel] = filtered[sel]
    return out


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
def enhance_to_binary(img: np.ndarray, block: int = 16):
    """Run the full enhancement and return (binary_ridges, mask, debug dict).

    ``binary_ridges`` has ridges = 1 (uint8); ``mask`` is the segmentation mask.
    """
    norm = normalize(img)
    mask = segment(norm, block=block)
    orient = orientation_field(norm, block=block)
    freq = ridge_frequency(norm, orient, mask)
    enhanced = gabor_enhance(norm, orient, freq)

    # ridges are the dark valleys of the cosine response -> negative side
    binary = (enhanced < 0).astype(np.uint8)
    binary[~mask] = 0

    debug = {"normalized": norm, "orientation": orient, "frequency": freq,
             "enhanced": enhanced}
    return binary, mask.astype(np.uint8), debug


def binarize_simple(img: np.ndarray, block: int = 16):
    """Fallback binarisation (CLAHE + adaptive threshold) without Gabor.

    Useful for already-clean or non-standard inputs.
    """
    norm = normalize(img)
    mask = segment(norm, block=block)
    g = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    th = cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 2 * block + 1, 5)
    th[~mask] = 0
    return th.astype(np.uint8), mask.astype(np.uint8), {"normalized": norm}
