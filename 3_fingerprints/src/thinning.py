"""Thinning / skeletonization algorithms.

Three methods, all operating on a binary image with ridges = 1:

1. ``morphological_skeleton``  -- the morphological skeleton from the lecture
   slides (scienianie.pdf):  S(A) = U_k S_k(A),
   S_k(A) = (A (-) kB) - [(A (-) kB) o B].
   Faithful to the formula; note the result is generally *disconnected*.

2. ``morphological_thinning`` -- iterative hit-or-miss thinning with the 8
   Golay/Gonzalez structuring elements shown on the last slides
   (thin(A,B) = A - (A (x) B), iterated over B1..B8).  Produces a connected
   ~1-px skeleton, so it is the morphological method actually usable for
   minutiae extraction.

3. ``k3m`` -- the K3M algorithm (Saeed, Tabedzki, Rybnik, Adamski, 2010).
   Weight tables A1..A5 and Apxl verified against the published algorithm.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


# ===========================================================================
# 1. Morphological skeleton  (erosion + opening)   -- scienianie.pdf p.176-177
# ===========================================================================
def morphological_skeleton(binary: np.ndarray,
                           kernel: np.ndarray | None = None) -> np.ndarray:
    """S(A) = U_k [(A (-) kB) - opening(A (-) kB, B)]."""
    if kernel is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))  # B = 3x3 square
    img = (binary > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    while cv2.countNonZero(img) > 0:
        opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
        sk = cv2.subtract(img, opened)        # S_k(A)
        skel = cv2.bitwise_or(skel, sk)
        img = cv2.erode(img, kernel)          # A (-) (k+1)B
    return (skel > 0).astype(np.uint8)


# ===========================================================================
# 2. Morphological hit-or-miss thinning            -- scienianie.pdf p.178-180
# ===========================================================================
# Golay/Gonzalez structuring elements:  1 = foreground, -1 = background,
# 0 = don't care.  The full set is the 4 rotations of each of two templates.
_THIN_B1 = np.array([[-1, -1, -1],
                     [0, 1, 0],
                     [1, 1, 1]], dtype=np.int8)
_THIN_B2 = np.array([[0, -1, -1],
                     [1, 1, -1],
                     [1, 1, 0]], dtype=np.int8)


def _thinning_elements() -> list[np.ndarray]:
    els = []
    for base in (_THIN_B1, _THIN_B2):
        se = base.copy()
        for _ in range(4):
            els.append(se)
            se = np.rot90(se)
    return els


_THIN_SE = _thinning_elements()


def hit_or_miss(img: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Binary hit-or-miss with a {1,0,-1} structuring element."""
    fg = se == 1
    bg = se == -1
    e1 = ndimage.binary_erosion(img > 0, structure=fg, border_value=0)
    e2 = ndimage.binary_erosion(img == 0, structure=bg, border_value=1)
    return (e1 & e2).astype(np.uint8)


def morphological_thinning(binary: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """thin(A) iterated over all 8 structuring elements until stable."""
    img = (binary > 0).astype(np.uint8)
    for _ in range(max_iter):
        before = img.sum()
        for se in _THIN_SE:
            img = img & (1 - hit_or_miss(img, se))   # thin = A - (A (x) B)
        if img.sum() == before:
            break
    return img


# ===========================================================================
# 3. K3M                                            -- Saeed et al. 2010
# ===========================================================================
# Neighbour weights (ring, clockwise from top):
#       128   1   2
#        64   X   4
#        32  16   8
_K3M_W = np.array([[128, 1, 2],
                   [64, 0, 4],
                   [32, 16, 8]], dtype=np.int32)

# Deletion lookup tables for phases 1..5 (weights = sum of object-neighbour
# weights).  A_n = border pixels with n..(n+2) *consecutive* object neighbours.
_A1 = {7, 14, 28, 56, 112, 131, 193, 224}
_A2 = {7, 14, 15, 28, 30, 56, 60, 112, 120, 131, 135, 193, 195, 224, 225, 240}
_A3 = {7, 14, 15, 28, 30, 31, 56, 60, 62, 112, 120, 124, 131, 135, 143,
       193, 195, 199, 224, 225, 227, 240, 241, 248}
_A4 = {7, 14, 15, 28, 30, 31, 56, 60, 62, 63, 112, 120, 124, 126, 131, 135,
       143, 159, 193, 195, 199, 207, 224, 225, 227, 231, 240, 241, 243, 248,
       249, 252}
_A5 = {7, 14, 15, 28, 30, 31, 56, 60, 62, 63, 112, 120, 124, 126, 131, 135,
       143, 159, 191, 193, 195, 199, 207, 224, 225, 227, 231, 239, 240, 241,
       243, 248, 249, 251, 252, 254}
# Final one-pixel-width pass (hand-tuned table from the paper).
_APXL = {3, 6, 7, 12, 14, 15, 24, 28, 30, 31, 48, 56, 60, 62, 63, 96, 112, 120,
         124, 126, 127, 129, 131, 135, 143, 159, 191, 192, 193, 195, 199, 207,
         223, 224, 225, 227, 231, 239, 240, 241, 243, 247, 248, 249, 251, 252,
         253, 254, 255}
_PHASES = (_A1, _A2, _A3, _A4, _A5)

# neighbour offsets matching _K3M_W (dy, dx, weight)
_OFFS = ((-1, 0, 1), (-1, 1, 2), (0, 1, 4), (1, 1, 8),
         (1, 0, 16), (1, -1, 32), (0, -1, 64), (-1, -1, 128))


def _border_mask(img: np.ndarray) -> np.ndarray:
    """Object pixels with at least one background pixel among 4-neighbours."""
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.int32)
    nb4 = ndimage.correlate((img > 0).astype(np.int32), cross,
                            mode="constant", cval=0)
    return (img > 0) & (nb4 < 4)


def k3m(binary: np.ndarray, max_iter: int = 200) -> np.ndarray:
    """K3M thinning -> 1-pixel-wide skeleton (ridges = 1)."""
    # pad by 1 so neighbour lookups never go out of bounds (border = background)
    P = np.zeros((binary.shape[0] + 2, binary.shape[1] + 2), dtype=np.uint8)
    P[1:-1, 1:-1] = (binary > 0).astype(np.uint8)

    def weight(y: int, x: int) -> int:
        w = 0
        for dy, dx, wt in _OFFS:
            if P[y + dy, x + dx]:
                w += wt
        return w

    for _ in range(max_iter):
        changed = False
        border = _border_mask(P)
        ys, xs = np.where(border)
        coords = list(zip(ys.tolist(), xs.tolist()))
        for table in _PHASES:               # phases 1..5
            for y, x in coords:
                if P[y, x] and weight(y, x) in table:
                    P[y, x] = 0
                    changed = True
        if not changed:
            break

    # final phase: reduce remaining 2-px segments to a single pixel
    ys, xs = np.where(P > 0)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if P[y, x] and weight(y, x) in _APXL:
            P[y, x] = 0

    return P[1:-1, 1:-1].copy()
