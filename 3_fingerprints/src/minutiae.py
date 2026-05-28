"""Minutiae extraction by the Crossing Number (CN) method.

For every ridge pixel of a 1-px skeleton:

    CN = 0.5 * sum_{i=1..8} | p_i - p_{i+1} |

over the 8 neighbours taken in circular order.  Then

    CN = 1 -> ridge ending      (zakonczenie)
    CN = 2 -> ordinary ridge pixel
    CN = 3 -> bifurcation        (bifurkacja)
    CN >= 4 -> crossing

Spurious minutiae (caused by skeleton artefacts, scan boundary, small gaps)
are filtered out afterwards.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def crossing_number(skel: np.ndarray) -> np.ndarray:
    """Per-pixel crossing number (0 on background pixels)."""
    s = (skel > 0).astype(np.int32)
    P = np.pad(s, 1)
    # neighbours in circular (clockwise) order
    nb = [P[0:-2, 0:-2], P[0:-2, 1:-1], P[0:-2, 2:], P[1:-1, 2:],
          P[2:, 2:], P[2:, 1:-1], P[2:, 0:-2], P[1:-1, 0:-2]]
    cn = np.zeros_like(s)
    for i in range(8):
        cn += np.abs(nb[i] - nb[(i + 1) % 8])
    return (cn // 2) * s


def _filter_border(points: np.ndarray, mask: np.ndarray, margin: int) -> np.ndarray:
    """Drop minutiae lying outside the mask eroded by ``margin`` pixels."""
    if points.size == 0 or mask is None:
        return points
    inner = ndimage.binary_erosion(mask > 0, iterations=int(margin))
    keep = [inner[y, x] for y, x in points]
    return points[np.array(keep, dtype=bool)] if points.size else points


def _remove_close(endings: np.ndarray, bifurcations: np.ndarray,
                  min_dist: float):
    """Remove minutiae that have another minutia within ``min_dist``.

    Broken ridges spawn pairs of close endings; spurs spawn an
    ending+bifurcation pair.  Both are dropped as unreliable.
    """
    endings = np.asarray(endings).reshape(-1, 2)
    bifurcations = np.asarray(bifurcations).reshape(-1, 2)
    n_e = len(endings)
    pts = np.vstack([endings, bifurcations]) if (n_e + len(bifurcations)) else \
        np.empty((0, 2))
    if len(pts) < 2:
        return endings, bifurcations

    tree = cKDTree(pts.astype(float))
    drop = set()
    for i, j in tree.query_pairs(min_dist):
        drop.add(i)
        drop.add(j)
    keep = np.array([k not in drop for k in range(len(pts))])
    return endings[keep[:n_e]], bifurcations[keep[n_e:]]


def detect_minutiae(skel: np.ndarray, mask: np.ndarray | None = None,
                    border_margin: int = 12, min_dist: float = 8.0,
                    do_filter: bool = True):
    """Return (endings, bifurcations) as arrays of [row, col].

    ``raw`` counts (before filtering) are returned too for the report.
    """
    cn = crossing_number(skel)
    endings = np.argwhere(cn == 1)
    bifurcations = np.argwhere(cn == 3)
    raw = (len(endings), len(bifurcations))

    if do_filter:
        endings = _filter_border(endings, mask, border_margin)
        bifurcations = _filter_border(bifurcations, mask, border_margin)
        endings, bifurcations = _remove_close(endings, bifurcations, min_dist)

    return endings, bifurcations, raw
