"""Post-processing to repair broken/over-segmented skeletons.

Required by the project: "Poprawa polaczen pomiedzy poprzerywanymi
scienionymi liniami papilarnymi" -- improve the connections between broken
thinned papillary lines.

Two stages:
  * before thinning : light morphological closing fills tiny ridge breaks so
                      the skeleton starts off more continuous;
  * after thinning  : remove tiny components, prune short spurs (false
                      branches from discretisation), and bridge nearby
                      collinear ridge endpoints (repair real gaps).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

_NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# --------------------------------------------------------------------------- #
# pre-thinning
# --------------------------------------------------------------------------- #
def close_gaps(binary: np.ndarray, ksize: int = 3, iterations: int = 1) -> np.ndarray:
    """Morphological closing to bridge small breaks in the binary ridge map."""
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    closed = cv2.morphologyEx((binary > 0).astype(np.uint8), cv2.MORPH_CLOSE,
                              se, iterations=iterations)
    return closed


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _neighbor_count(sk: np.ndarray) -> np.ndarray:
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)
    return ndimage.correlate((sk > 0).astype(np.int32), k,
                             mode="constant", cval=0) * (sk > 0)


def _neighbors(sk: np.ndarray, y: int, x: int):
    h, w = sk.shape
    out = []
    for dy, dx in _NB8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and sk[ny, nx]:
            out.append((ny, nx))
    return out


# --------------------------------------------------------------------------- #
# post-thinning cleanup
# --------------------------------------------------------------------------- #
def remove_small_components(skel: np.ndarray, min_size: int = 10) -> np.ndarray:
    sk = (skel > 0).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
    out = np.zeros_like(sk)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            out[lbl == i] = 1
    return out


def prune_spurs(skel: np.ndarray, max_len: int = 10, rounds: int = 5) -> np.ndarray:
    """Trace each endpoint; if its branch joins the skeleton within ``max_len``
    pixels, it is a spur and gets deleted (the junction pixel is kept)."""
    sk = (skel > 0).astype(np.uint8)
    for _ in range(rounds):
        nc = _neighbor_count(sk)
        endpoints = [tuple(p) for p in np.argwhere(nc == 1)]
        changed = False
        for ep in endpoints:
            if sk[ep] == 0:
                continue
            path = [ep]
            seen = {ep}
            while True:
                cy, cx = path[-1]
                nbrs = _neighbors(sk, cy, cx)
                if len(nbrs) >= 3 and len(path) > 1:
                    # reached a junction -> drop the spur (keep junction)
                    if len(path) - 1 <= max_len:
                        for p in path[:-1]:
                            sk[p] = 0
                        changed = True
                    break
                unvisited = [p for p in nbrs if p not in seen]
                if not unvisited:
                    # dead-end short segment
                    if len(path) <= max_len:
                        for p in path:
                            sk[p] = 0
                        changed = True
                    break
                nxt = unvisited[0]
                path.append(nxt)
                seen.add(nxt)
                if len(path) > max_len + 1:
                    break  # long branch -> genuine ridge, keep
        if not changed:
            break
    return sk


def _endpoint_direction(sk: np.ndarray, ep, span: int = 6) -> np.ndarray:
    """Outward direction at an endpoint (points away from the ridge body)."""
    path = [ep]
    seen = {ep}
    for _ in range(span):
        cy, cx = path[-1]
        nxt = [p for p in _neighbors(sk, cy, cx) if p not in seen]
        if not nxt:
            break
        path.append(nxt[0])
        seen.add(nxt[0])
    inner = np.array(path[-1], dtype=float)
    head = np.array(ep, dtype=float)
    v = head - inner
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-6 else np.array([0.0, 0.0])


def bridge_endpoints(skel: np.ndarray, max_gap: float = 12.0,
                     angle_tol_deg: float = 35.0) -> np.ndarray:
    """Connect endpoint pairs that are close and roughly collinear."""
    sk = (skel > 0).astype(np.uint8)
    nc = _neighbor_count(sk)
    endpoints = [tuple(p) for p in np.argwhere(nc == 1)]
    if len(endpoints) < 2:
        return sk

    dirs = {ep: _endpoint_direction(sk, ep) for ep in endpoints}
    cos_tol = np.cos(np.radians(angle_tol_deg))
    pts = np.array(endpoints, float)

    # candidate pairs within max_gap (KD-tree avoids O(n^2)), nearest first
    tree = cKDTree(pts)
    order = []
    for i, j in tree.query_pairs(max_gap):
        d = np.hypot(*(pts[i] - pts[j]))
        if d > 1.0:
            order.append((d, i, j))
    order.sort(key=lambda t: t[0])

    used = set()
    for d, i, j in order:
        if i in used or j in used:
            continue
        e1, e2 = endpoints[i], endpoints[j]
        v = (pts[j] - pts[i]) / d               # unit vector e1 -> e2
        # e1's outward dir should align with v; e2's with -v
        if np.dot(dirs[e1], v) >= cos_tol and np.dot(dirs[e2], -v) >= cos_tol:
            cv2.line(sk, (e1[1], e1[0]), (e2[1], e2[0]), 1, 1)
            used.add(i)
            used.add(j)
    return sk


def repair_skeleton(skel: np.ndarray, min_size: int = 12, spur_len: int = 10,
                    max_gap: float = 12.0) -> np.ndarray:
    """Full post-thinning repair chain."""
    sk = remove_small_components(skel, min_size=min_size)
    sk = prune_spurs(sk, max_len=spur_len)
    sk = bridge_endpoints(sk, max_gap=max_gap)
    sk = prune_spurs(sk, max_len=spur_len // 2, rounds=2)  # clean any new stubs
    return sk
