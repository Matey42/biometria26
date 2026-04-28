"""Iris recognition pipeline (Daugman approach), class-based.

Architecture
------------

    Circle, SegmentationResult, IrisCode   - immutable data containers
    IrisSegmenter                          - binarize / pupil / iris / unwrap
    IrisEncoder                            - Gabor wavelet -> iris code
    IrisMatcher                            - rotation-tolerant Hamming
    IrisRecognitionPipeline                - end-to-end driver

The original functional API (``segment``, ``encode_iris``,
``hamming_distance``, ``process_image``, ``to_grayscale``) is preserved as
thin module-level wrappers so the existing GUI and evaluator keep working.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter1d, median_filter
from scipy.signal import convolve2d


# ---------------------------------------------------------------------------
# Shared occlusion detector
# ---------------------------------------------------------------------------

def _detect_eyelid(
    unwrapped: np.ndarray,
    k_bright: float = 1.8,
    k_dark: float = 2.8,
    coverage: float = 0.5,
    min_depth_frac: float = 0.12,
    max_depth_frac: float = 0.85,
    smooth_cols: int | None = None,
) -> np.ndarray:
    """Detect the eyelid / eyelash occlusion as a smooth radial boundary.

    .. note::
       **Legacy.** This polar outlier detector predates the parabola-based
       lid localizer (Adam et al.) below and is no longer used by
       :func:`unwrap_masks` or the pipeline. It is kept only as a
       geometry-free fallback. The active eyelid mask comes from
       :func:`_localize_eyelids` / :func:`_detect_cartesian_eyelids`.

    Returns a boolean mask (True = occluded by a lid) shaped like
    ``unwrapped``.

    Why a boundary instead of per-pixel outliers
    ---------------------------------------------
    The eyelid is a single *connected* occluder. It enters the iris ring
    from the outer (sclera-side) edge near the top of the eye (θ≈3π/2) and
    the bottom (θ≈π/2); it never appears as isolated specks in the middle
    of clean iris. The old detector flagged every pixel that deviated from
    its row's median, which peppered perfectly good iris texture (crypts and
    furrows are naturally darker/brighter than their neighbours) and never
    tracked the lid's actual shape.

    Here we model the lid the way it physically occludes. In the rubber-sheet
    unwrap a row is a radius — row 0 is the pupil edge (always iris), the
    bottom row is the limbus. For each angular column θ we measure how far
    the occlusion reaches *inward from the outer edge*: the boundary row
    ``b[θ]`` is the innermost row such that the outer block ``[b:H)`` is
    majority non-iris. "Non-iris" means clearly brighter (eyelid skin /
    sclera) or darker (eyelash) than the typical iris *at that radius*.

    The brightness test is taken per row (per radius), across angle. That is
    what cancels the iris's natural radial ramp — it lightens toward the
    limbus, so a single global reference would flag the whole outer ring as
    "skin" and shave a band off good iris everywhere. The lid only spans the
    pole sectors, so each row's median is still clean iris and a reliable
    reference. De-peppering then comes from the contiguity requirement below,
    not from per-pixel thresholding.

    Columns whose outer run is too shallow (``< min_depth_frac``) keep their
    whole radial range: that is just limbus bleed or a stray speck, not a
    lid. So the mask localizes itself to the lid sectors with no hard-coded
    angular cut, and the per-column depth is finally median-smoothed along
    the (periodic) angular axis into one continuous eyelid curve.
    """
    u = unwrapped.astype(np.float64)
    h, w = u.shape
    if smooth_cols is None:
        smooth_cols = max(5, w // 24)

    # Per-row (per-radius) robust reference, taken across angle, so the iris's
    # radial brightness ramp is cancelled and only true outliers — lid skin
    # (bright) and eyelash (dark) — stand out.
    med = np.median(u, axis=1, keepdims=True)
    mad = np.median(np.abs(u - med), axis=1, keepdims=True) * 1.4826 + 1e-6
    bright = u > med + k_bright * mad      # eyelid skin / sclera intrusion
    dark = u < med - k_dark * mad          # eyelash hair
    occ = bright | dark

    # If most of the ring reads as "non-iris" the brightness reference is
    # unreliable (over-exposed / mis-segmented frame); refuse to mask rather
    # than wipe the whole iris. Specular handling still runs separately.
    if occ.mean() > 0.6:
        return np.zeros((h, w), dtype=bool)

    # Suffix coverage: fraction of occluded pixels in rows [r:H) per column.
    suffix = np.cumsum(occ[::-1].astype(np.float64), axis=0)[::-1]
    rows_below = np.arange(h, 0, -1, dtype=np.float64)[:, None]
    frac = suffix / rows_below
    qualifies = frac >= coverage          # outer block is majority occluded
    has_lid = qualifies.any(axis=0)
    boundary = np.where(has_lid, qualifies.argmax(axis=0), h).astype(np.float64)

    # Reject runs that are too shallow (noise / limbus) and clamp runs that
    # would swallow almost the whole column (keep a sliver of inner iris).
    depth = h - boundary
    boundary[depth < min_depth_frac * h] = h
    floor = h - int(max_depth_frac * h)
    boundary = np.maximum(boundary, floor)

    # The lid is a smooth curve in angle; a circular median filter removes
    # column-to-column jaggedness while preserving the flat b≈H plateau over
    # the clean iris on the sides of the eye (no spilling onto good texture).
    boundary = median_filter(boundary, size=smooth_cols, mode="wrap")

    rows = np.arange(h)[:, None]
    return rows >= boundary[None, :]


def _detect_specular(
    unwrapped: np.ndarray,
    specular_abs: float | None = 250.0,
    dilate: int = 2,
) -> np.ndarray:
    """Flag saturated specular highlights (the flash dot near the pupil).

    These are small, bright and can sit anywhere — including the inner iris
    the eyelid detector deliberately trusts — so they get their own absolute
    threshold plus a little dilation to cover the bloom around each hotspot.
    The cutoff is kept near saturation (250): the unwrap is CLAHE-normalised,
    so a lower threshold would tag ordinary bright iris texture and pepper the
    mask, exactly what this rewrite set out to avoid.
    """
    if specular_abs is None:
        return np.zeros(unwrapped.shape, dtype=bool)
    spec = unwrapped.astype(np.float64) >= specular_abs
    if dilate and spec.any():
        spec = binary_dilation(spec, iterations=dilate)
    return spec


def _unwrap_sample_coordinates(seg: "SegmentationResult") -> tuple[np.ndarray, np.ndarray]:
    """Return source-image coordinates for each pixel in ``seg.unwrapped``."""
    h, w = seg.unwrapped.shape
    thetas = np.linspace(0.0, 2.0 * np.pi, w, endpoint=False)
    rs = np.linspace(0.0, 1.0, h)
    rr = (seg.pupil.r + (seg.iris.r - seg.pupil.r) * rs)[:, None]
    xs = seg.pupil.cx + rr * np.cos(thetas)[None, :]
    ys = seg.pupil.cy + rr * np.sin(thetas)[None, :]
    return xs, ys


def _anisotropic_diffusion(
    gray: np.ndarray,
    niter: int = 6,
    kappa: float = 0.08,
    gamma: float = 0.25,
) -> np.ndarray:
    """Perona-Malik anisotropic diffusion (paper Eq. 1, section 3.3).

    Smooths the iris texture while keeping the eyelid boundaries sharp, so
    the following Canny step yields clean lid edges instead of a tangle of
    crypt / furrow responses. Uses the 4-nearest-neighbour scheme

        I^{t+1} = I^t + gamma * (c_N.dN + c_S.dS + c_E.dE + c_W.dW)

    with the edge-stopping conduction c(grad) = exp(-(grad/kappa)^2). The
    image is processed in the normalised [0, 1] range, so ``kappa = 0.08``
    is the gradient scale that separates lid edges from texture; ``gamma =
    0.25`` is the stability limit and 6 iterations matches the paper. This
    matches eyelid_paper_from_scratch.ipynb exactly (output back in 0..255).
    """
    img = gray.astype(np.float32) / 255.0
    for _ in range(niter):
        north = np.zeros_like(img)
        south = np.zeros_like(img)
        east = np.zeros_like(img)
        west = np.zeros_like(img)
        north[:-1, :] = img[1:, :] - img[:-1, :]
        south[1:, :] = img[:-1, :] - img[1:, :]
        east[:, :-1] = img[:, 1:] - img[:, :-1]
        west[:, 1:] = img[:, :-1] - img[:, 1:]
        img += gamma * (
            np.exp(-(north / kappa) ** 2) * north
            + np.exp(-(south / kappa) ** 2) * south
            + np.exp(-(east / kappa) ** 2) * east
            + np.exp(-(west / kappa) ** 2) * west
        )
    return np.clip(img * 255, 0, 255).astype(np.uint8)


@dataclass
class _Parabola:
    """An eyelid arc as ``row = a * (col - h)^2 + k`` (vertex form).

    Image coordinates: ``col`` is x, ``row`` is y, with the vertex at
    ``(h, k)``. ``a`` is the curvature; its sign separates an upper lid
    (``a > 0``: the arc opens toward larger rows, i.e. dips down into the
    iris) from a lower lid (``a < 0``). ``score`` is the mean
    horizontal-edge Sobel gradient along the arc — the paper's selection
    criterion (Eq. 3-4). ``length`` is the seed edge's pixel count and
    ``rmse`` the fit residual, used only for diagnostics / scoring weight.
    """

    a: float
    h: float
    k: float
    score: float = 0.0
    length: int = 0
    rmse: float = float("nan")
    source: str = "candidate"

    def y(self, cols: np.ndarray | float) -> np.ndarray | float:
        c = np.asarray(cols, dtype=np.float64)
        return self.a * (c - self.h) ** 2 + self.k

    # Backwards-compatible alias (the old code called this ``rows_at``).
    def rows_at(self, cols: np.ndarray | float) -> np.ndarray | float:
        return self.y(cols)


def _fit_parabola(xs: np.ndarray, ys: np.ndarray) -> "dict | None":
    """Least-squares fit of ``y = a2*x^2 + a1*x + a0``, returned in vertex form.

    Returns a dict carrying the curvature ``a``, vertex ``(h, k)``, fit
    ``rmse``, seed ``length`` and the edge's bounding box, or ``None`` for a
    near-vertical edge (an eyelash) where ``y`` is not a function of ``x``
    and the parabola fit is meaningless. Mirrors fit_parabola() in
    eyelid_paper_from_scratch.ipynb.
    """
    if len(xs) < 6 or np.ptp(xs) < 4:
        return None
    try:
        a2, a1, a0 = np.polyfit(xs, ys, 2)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite([a2, a1, a0]).all():
        return None
    if abs(a2) < 1e-7:
        h = float(np.mean(xs))
        k = float(a2 * h * h + a1 * h + a0)
    else:
        h = float(-a1 / (2 * a2))
        k = float(a0 - a1 * a1 / (4 * a2))
    pred = a2 * xs ** 2 + a1 * xs + a0
    rmse = float(np.sqrt(np.mean((pred - ys) ** 2)))
    return {
        "a": float(a2), "h": h, "k": k, "rmse": rmse, "length": int(len(xs)),
        "x_min": float(xs.min()), "x_max": float(xs.max()),
        "y_min": float(ys.min()), "y_max": float(ys.max()),
    }


def _connected_edge_components(
    edge_mask: np.ndarray, min_pixels: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray, int]], float, float]:
    """Split a restricted Canny map into edge candidates (paper section 3.4).

    "The mean length of all the remaining edges is then computed, and used as
    threshold to eliminate the smallest ones that come mainly from iris
    texture." Components shorter than ``max(mean_length, min_pixels)`` are
    dropped; the survivors are returned as ``(xs, ys, area)`` point sets.
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        edge_mask.astype(np.uint8), 8)
    sizes = [stats[i, cv2.CC_STAT_AREA] for i in range(1, n_labels)
             if stats[i, cv2.CC_STAT_AREA] >= 2]
    mean_length = float(np.mean(sizes)) if sizes else 0.0
    threshold = max(mean_length, float(min_pixels))
    components = []
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < threshold:
            continue
        ys, xs = np.where(labels == i)
        components.append((xs.astype(float), ys.astype(float), area))
    return components, mean_length, threshold


def _plausible_candidate(
    fit: dict, kind: str, iris: "Circle", pupil: "Circle",
) -> bool:
    """A-priori lid filter (paper section 3.4): reject edges that cannot be a lid.

    A real lid arc is wide and shallow (``span_x`` dominates ``span_y``), fits
    a parabola tightly, is roughly centred under the iris, has bounded
    curvature, and — by the a-priori direction knowledge — opens the right way
    (``a > 0`` upper, ``a < 0`` lower) with its vertex on the correct side of
    the pupil. Mirrors plausible_candidate() in the from-scratch notebook.
    """
    span_x = fit["x_max"] - fit["x_min"]
    span_y = fit["y_max"] - fit["y_min"]
    if span_x < max(10.0, 0.20 * iris.r):
        return False
    if span_x < 0.90 * span_y:
        return False
    if fit["rmse"] > max(8.0, 0.15 * iris.r):
        return False
    if abs(fit["h"] - iris.cx) > 1.2 * iris.r:
        return False
    if abs(fit["a"]) * iris.r > 0.85:
        return False
    if kind == "upper":
        return fit["a"] > 0 and fit["k"] < pupil.cy - 0.60 * pupil.r
    return fit["a"] < 0 and fit["k"] > pupil.cy + 0.60 * pupil.r


def _arc_grad_scores(
    gradient: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    kind: str,
    iris: "Circle",
    pupil: "Circle",
    min_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean horizontal-edge gradient along many candidate arcs at once.

    ``xs`` is the shared column sampling ``(N,)`` and ``ys`` holds one row per
    arc ``(M, N)``. Each arc is scored by the mean of ``gradient`` over the
    samples that lie in the image, inside ``1.45 r``, outside the pupil and on
    the lid's own side of it. Sampling is nearest-neighbour (the gradient is
    already blurred), which lets the whole bank be evaluated with numpy fancy
    indexing instead of thousands of per-arc ``cv2.remap`` calls — turning the
    fallback search from tens of seconds into milliseconds. Arcs with fewer
    than ``min_count`` valid samples score ``-inf``. Returns ``(means,
    counts)`` of shape ``(M,)``.
    """
    h_img, w_img = gradient.shape
    xs_row = xs[None, :]
    in_img = (ys >= 0) & (ys < h_img)
    in_iris = (xs_row - iris.cx) ** 2 + (ys - iris.cy) ** 2 <= (1.45 * iris.r) ** 2
    outside_pupil = (xs_row - pupil.cx) ** 2 + (ys - pupil.cy) ** 2 > (1.80 * pupil.r) ** 2
    if kind == "upper":
        side = ys < pupil.cy - 0.60 * pupil.r
    else:
        side = ys > pupil.cy + 0.60 * pupil.r
    valid = in_img & in_iris & outside_pupil & side

    xi = np.clip(np.rint(xs).astype(np.intp), 0, w_img - 1)
    yi = np.clip(np.rint(ys).astype(np.intp), 0, h_img - 1)
    sampled = gradient[yi, xi[None, :]]
    counts = valid.sum(axis=1)
    sums = np.where(valid, sampled, 0.0).sum(axis=1)
    means = np.full(ys.shape[0], -np.inf, dtype=np.float64)
    ok = counts >= min_count
    means[ok] = sums[ok] / counts[ok]
    return means, counts


def _score_refined_parabola(
    fit: dict, gradient: np.ndarray, kind: str, iris: "Circle", pupil: "Circle",
) -> "_Parabola | None":
    """Refine curvature by horizontal-gradient maximisation (paper Eq. 4).

    The vertex is held fixed and the curvature ``a`` is swept over
    ``[0.1 a0, 2 a0]``; each trial arc is scored on the vertical-derivative
    Sobel image over the iris region and weighted by a small bonus for longer
    / better-supported arcs. The best-scoring arc is returned. Mirrors
    score_refined_parabola() in the from-scratch notebook (vectorised).
    """
    h_img, w_img = gradient.shape
    xs = np.linspace(max(0, iris.cx - 1.20 * iris.r),
                     min(w_img - 1, iris.cx + 1.20 * iris.r),
                     max(80, int(2.4 * iris.r)))
    a0, h0, k0 = fit["a"], fit["h"], fit["k"]

    if kind == "upper":
        if a0 <= 0:
            return None
        curvatures = np.linspace(max(1e-8, 0.10 * a0), 2.0 * a0, 31)
    else:
        if a0 >= 0:
            return None
        curvatures = np.linspace(2.0 * a0, min(-1e-8, 0.10 * a0), 31)

    ys = curvatures[:, None] * (xs[None, :] - h0) ** 2 + k0
    min_count = max(16, int(0.25 * iris.r))
    means, counts = _arc_grad_scores(gradient, xs, ys, kind, iris, pupil, min_count)
    bonus = np.minimum(1.35, 0.75 + 0.25 * counts / len(xs)
                       + 0.20 * np.sqrt(fit["length"] / max(iris.r, 1.0)))
    scores = means * bonus
    scores[~np.isfinite(means)] = -np.inf
    j = int(np.argmax(scores))
    if not np.isfinite(scores[j]):
        return None
    return _Parabola(a=float(curvatures[j]), h=float(h0), k=float(k0),
                     score=float(scores[j]), length=int(fit["length"]),
                     rmse=fit["rmse"])


def _fallback_gradient_search(
    gradient: np.ndarray, kind: str, iris: "Circle", pupil: "Circle",
) -> "_Parabola | None":
    """Brute-force lid search used when no clean edge component survives.

    Still uses the paper's horizontal-gradient criterion: it sweeps vertex
    position and curvature directly and keeps the arc that maximises the mean
    Sobel-dy gradient over the iris region. This is what lets "detection
    happen" even on noisy / heavily-occluded eyes. Mirrors
    fallback_gradient_search() in the notebook, vectorised over the curvature
    × vertex-height bank (per horizontal vertex position) via
    :func:`_arc_grad_scores`.
    """
    h_img, w_img = gradient.shape
    xs = np.linspace(max(0, iris.cx - 1.20 * iris.r),
                     min(w_img - 1, iris.cx + 1.20 * iris.r),
                     max(80, int(2.4 * iris.r)))

    if kind == "upper":
        vertices_y = np.linspace(max(0, iris.cy - 0.95 * iris.r),
                                 max(0, pupil.cy - 1.05 * pupil.r), 28)
        curvatures = np.linspace(0.02 / max(iris.r, 1.0),
                                 0.80 / max(iris.r, 1.0), 40)
    else:
        vertices_y = np.linspace(min(h_img - 1, pupil.cy + 1.05 * pupil.r),
                                 min(h_img - 1, iris.cy + 0.95 * iris.r), 28)
        curvatures = -np.linspace(0.02 / max(iris.r, 1.0),
                                  0.80 / max(iris.r, 1.0), 40)

    min_count = max(16, int(0.25 * iris.r))
    n_k = vertices_y.size
    best = None
    for h0 in np.linspace(iris.cx - 0.25 * iris.r, iris.cx + 0.25 * iris.r, 7):
        dx2 = (xs - h0) ** 2
        # Arc bank: ys[a, k0, x] = a*dx2 + k0, flattened to (40*28, N).
        ys = (curvatures[:, None, None] * dx2[None, None, :]
              + vertices_y[None, :, None]).reshape(-1, xs.size)
        means, counts = _arc_grad_scores(gradient, xs, ys, kind, iris, pupil, min_count)
        j = int(np.argmax(means))
        if np.isfinite(means[j]) and (best is None or means[j] > best.score):
            ai, ki = divmod(j, n_k)
            best = _Parabola(a=float(curvatures[ai]), h=float(h0),
                             k=float(vertices_y[ki]), score=float(means[j]),
                             length=int(counts[j]), source="fallback")
    return best


def _eyelid_gray(seg: "SegmentationResult") -> np.ndarray:
    """Grayscale the eyelid localizer runs on — the raw (pre-CLAHE) image
    when available, matching eyelid_paper_from_scratch.ipynb."""
    g = getattr(seg, "gray_raw", None)
    return g if g is not None else seg.gray


def _localize_eyelids(seg: "SegmentationResult") -> dict:
    """Locate the upper/lower eyelid arcs — the four-step Adam et al. method.

    Faithful port of localize_eyelids() in eyelid_paper_from_scratch.ipynb,
    driven by the project's already-segmented pupil / iris circles:

    1. anisotropic-diffusion preprocessing (section 3.3) on the *raw* gray;
    2. Canny, restricted to upper / lower iris candidate boxes that exclude
       the pupil and the left/right limbus sectors (section 3.4);
    3. connected edges → horizontal parabola fits → a-priori plausibility
       filter (section 3.4);
    4. curvature refinement by horizontal-gradient maximisation, best arc per
       lid (section 3.5), with a gradient-only fallback when Canny is too
       fragmented. Each lid is reported as found; it only ever *occludes*
       the iris it overlaps (see :func:`_detect_cartesian_eyelids`).

    Returns a dict with the chosen ``upper`` / ``lower`` :class:`_Parabola`
    (or ``None``) plus the ``smooth`` / ``edges`` / ``gradient`` intermediates
    and component counts, so the walkthrough can show the same panels as the
    from-scratch notebook.
    """
    gray = _eyelid_gray(seg)
    iris, pupil = seg.iris, seg.pupil
    empty = {
        "smooth": gray,
        "edges": np.zeros(gray.shape, dtype=np.uint8),
        "gradient": np.zeros(gray.shape, dtype=np.float32),
        "upper": None, "lower": None,
        "upper_components": 0, "lower_components": 0,
        "upper_candidates": [], "lower_candidates": [],
    }
    if iris.r <= pupil.r + 4 or iris.r < 10:
        return empty

    # 1. Anisotropic diffusion, then Canny with median-derived thresholds.
    smooth = _anisotropic_diffusion(gray, niter=6, kappa=0.08, gamma=0.25)
    median = float(np.median(smooth))
    edges = cv2.Canny(smooth, int(max(5, 0.66 * median)),
                      int(min(255, 1.33 * median)), L2gradient=True)

    # 2. Upper / lower candidate boxes: inside the iris (≤1.45r), clear of the
    #    pupil (≥1.60 pupil r), within a central band, split above/below pupil.
    h_img, w_img = gray.shape
    yy, xx = np.ogrid[:h_img, :w_img]
    iris_region = (xx - iris.cx) ** 2 + (yy - iris.cy) ** 2 <= (1.45 * iris.r) ** 2
    pupil_region = (xx - pupil.cx) ** 2 + (yy - pupil.cy) ** 2 <= (1.60 * pupil.r) ** 2
    center_band = np.abs(xx - iris.cx) <= 1.25 * iris.r
    upper_roi = (iris_region & (~pupil_region) & center_band
                 & (yy < pupil.cy - 0.60 * pupil.r) & (yy > iris.cy - 1.45 * iris.r))
    lower_roi = (iris_region & (~pupil_region) & center_band
                 & (yy > pupil.cy + 0.60 * pupil.r) & (yy < iris.cy + 1.45 * iris.r))

    min_pixels = max(6, int(0.03 * iris.r))
    upper_components, _, _ = _connected_edge_components((edges > 0) & upper_roi, min_pixels)
    lower_components, _, _ = _connected_edge_components((edges > 0) & lower_roi, min_pixels)

    # 4. Selection gradient: vertical-derivative Sobel of the raw gray (lid =
    #    near-horizontal edge), lightly blurred. The paper scores arcs on this.
    gradient = np.abs(cv2.Sobel(gray.astype(np.float32) / 255.0,
                                cv2.CV_32F, 0, 1, ksize=3))
    gradient = cv2.GaussianBlur(gradient, (3, 3), 0)

    def select(components, kind):
        scored = []
        for xs, ys, _ in components:
            fit = _fit_parabola(xs, ys)
            if fit is None or not _plausible_candidate(fit, kind, iris, pupil):
                continue
            refined = _score_refined_parabola(fit, gradient, kind, iris, pupil)
            if refined is not None:
                scored.append(refined)
        if scored:
            return max(scored, key=lambda c: c.score), scored
        # No clean edge component survived: fall back to a direct
        # gradient-maximising search so detection still happens.
        return _fallback_gradient_search(gradient, kind, iris, pupil), []

    upper, upper_scored = select(upper_components, "upper")
    lower, lower_scored = select(lower_components, "lower")

    return {
        "smooth": smooth, "edges": edges, "gradient": gradient,
        "upper": upper, "lower": lower,
        "upper_components": len(upper_components),
        "lower_components": len(lower_components),
        "upper_candidates": upper_scored, "lower_candidates": lower_scored,
    }


def _lid_parabolas(seg: "SegmentationResult") -> dict[str, "_Parabola | None"]:
    """Convenience wrapper: just the chosen ``{"upper", "lower"}`` arcs."""
    res = _localize_eyelids(seg)
    return {"upper": res["upper"], "lower": res["lower"]}


def _detect_cartesian_eyelids(
    seg: "SegmentationResult",
    pars: "dict[str, _Parabola | None] | None" = None,
) -> np.ndarray:
    """Eyelid occlusion mask in unwrap space (True = occluded by a lid).

    Locates the lid arcs with :func:`_lid_parabolas` (Adam et al.'s method),
    then samples each arc at every unwrap pixel's source coordinate. A pixel
    is occluded when it lies on the covered side of a lid — above the upper
    arc or below the lower arc — *and* inside the iris disk. This is the
    "only where they overlap the iris" rule: a lid sitting clear of the iris
    (e.g. an upper lid above the limbus) has no iris pixels on its covered
    side, so it removes nothing. Pass ``pars`` to reuse an already-computed
    localization instead of recomputing it.
    """
    out = np.zeros(seg.unwrapped.shape, dtype=bool)
    iris = seg.iris
    if pars is None:
        pars = _lid_parabolas(seg)
    if pars["upper"] is None and pars["lower"] is None:
        return out

    sample_xs, sample_ys = _unwrap_sample_coordinates(seg)
    in_iris = (sample_xs - iris.cx) ** 2 + (sample_ys - iris.cy) ** 2 <= float(iris.r) ** 2
    upper, lower = pars["upper"], pars["lower"]
    if upper is not None:
        out |= in_iris & (sample_ys <= upper.y(sample_xs))
    if lower is not None:
        out |= in_iris & (sample_ys >= lower.y(sample_xs))
    return out


def _curve_points(
    par: "_Parabola", iris: "Circle", pupil: "Circle",
    shape: tuple[int, int], kind: str, samples: int = 240,
) -> np.ndarray:
    """Integer (x, y) points of a lid arc, clipped to the iris region.

    Matches curve_points() in the from-scratch notebook: the arc is sampled
    across ±1.20r, kept where it stays in the image, inside 1.45r, and on the
    lid's own side of the pupil — so the drawn curve hugs the iris instead of
    shooting off into the eyelid skin.
    """
    h_img, w_img = shape[:2]
    xs = np.linspace(max(0, iris.cx - 1.20 * iris.r),
                     min(w_img - 1, iris.cx + 1.20 * iris.r), samples)
    ys = par.y(xs)
    valid = (ys >= 0) & (ys < h_img)
    valid &= (xs - iris.cx) ** 2 + (ys - iris.cy) ** 2 <= (1.45 * iris.r) ** 2
    if kind == "upper":
        valid &= ys < pupil.cy - 0.60 * pupil.r
    else:
        valid &= ys > pupil.cy + 0.60 * pupil.r
    return np.column_stack([xs[valid], ys[valid]]).astype(np.int32)


def eyelid_visibility_mask(
    seg: "SegmentationResult",
    pars: "dict[str, _Parabola | None] | None" = None,
) -> np.ndarray:
    """Cartesian boolean mask: True = iris pixel still visible (not behind a lid).

    The same construction as iris_visibility_mask() in the from-scratch
    notebook: the iris disk, minus everything above the upper lid arc and
    below the lower lid arc. Handy for visualising "which iris survives" on
    the source image (the unwrap-space equivalent is :func:`unwrap_masks`'s
    ``eyelid`` layer).
    """
    h_img, w_img = _eyelid_gray(seg).shape
    iris = seg.iris
    yy, xx = np.ogrid[:h_img, :w_img]
    mask = (xx - iris.cx) ** 2 + (yy - iris.cy) ** 2 <= float(iris.r) ** 2
    if pars is None:
        pars = _lid_parabolas(seg)
    if pars["upper"] is not None:
        mask &= yy >= pars["upper"].y(xx)
    if pars["lower"] is not None:
        mask &= yy <= pars["lower"].y(xx)
    return mask


def draw_eyelid_overlay(
    seg: "SegmentationResult",
    pars: "dict[str, _Parabola | None] | None" = None,
) -> np.ndarray:
    """BGR debug image: iris/pupil circles plus the fitted eyelid parabolas.

    Drawn the same way as eyelid_paper_from_scratch.ipynb so the two can be
    compared side by side: **yellow** iris circle, **magenta** pupil circle,
    **green** upper-lid arc, **red** lower-lid arc, each clipped to the iris
    region. Visual lid-tracking quality is the signal to tune on — on MMU the
    recognition metrics (d'/EER) are nearly flat to the eyelid mask. Pass
    ``pars`` to reuse an already-computed localization.
    """
    canvas = cv2.cvtColor(_eyelid_gray(seg), cv2.COLOR_GRAY2BGR)
    iris, pupil = seg.iris, seg.pupil
    cv2.circle(canvas, (iris.cx, iris.cy), iris.r, (0, 255, 255), 1)    # yellow
    cv2.circle(canvas, (pupil.cx, pupil.cy), pupil.r, (255, 0, 255), 1)  # magenta
    if pars is None:
        pars = _lid_parabolas(seg)
    for kind, colour in (("upper", (0, 255, 0)), ("lower", (0, 0, 255))):
        par = pars[kind]
        if par is None:
            continue
        pts = _curve_points(par, iris, pupil, canvas.shape, kind)
        if len(pts) > 1:
            cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False,
                          colour, 2, cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Circle:
    cx: int
    cy: int
    r: int


@dataclass
class SegmentationResult:
    gray: np.ndarray
    pupil_binary: np.ndarray
    iris_binary: np.ndarray
    pupil: Circle
    iris: Circle
    unwrapped: np.ndarray
    # Optional 0..1 plausibility score for the segmentation. Set by
    # IrisSegmenter.segment; downstream code can use it to discard
    # poorly-segmented images instead of poisoning the matcher.
    quality: float = 0.0
    # Raw grayscale *before* bilateral + CLAHE. The eyelid localizer runs on
    # this (like eyelid_paper_from_scratch.ipynb): CLAHE amplifies iris
    # texture into a tangle of spurious Canny edges, which is exactly what
    # the anisotropic-diffusion → Canny lid search must not see. Falls back
    # to ``gray`` when a result is built without it.
    gray_raw: np.ndarray | None = None


@dataclass
class IrisCode:
    bits: np.ndarray            # uint8 array of 0 / 1
    mask: np.ndarray            # 1 = valid bit, 0 = masked-out (eyelid)
    shape: tuple[int, int]      # (num_bands, samples_per_band * 2)


# ===========================================================================
# Segmenter
# ===========================================================================

class IrisSegmenter:
    """Grayscale, binarize, locate pupil, locate iris, and unwrap.

    Parameters
    ----------
    x_pupil, x_iris
        Divisors of the mean image intensity P. The spec defines two
        thresholds ``P_P = P / X_P`` (stricter, isolates the pupil) and
        ``P_I = P / X_I`` (looser, isolates the iris).
    unwrap_h, unwrap_w
        Radial × angular resolution of the polar-unwrapped iris.
    """

    def __init__(
        self,
        x_pupil: float = 3.0,
        x_iris: float = 1.4,
        unwrap_h: int = 64,
        unwrap_w: int = 360,
        denoise: bool = True,
        use_clahe: bool = True,
        clahe_clip: float = 2.0,
        clahe_tile: int = 8,
        normalize_unwrap: bool = True,
    ):
        self.x_pupil = x_pupil
        self.x_iris = x_iris
        self.unwrap_h = unwrap_h
        self.unwrap_w = unwrap_w
        self.denoise = denoise
        self.use_clahe = use_clahe
        self.clahe_clip = clahe_clip
        self.clahe_tile = clahe_tile
        self.normalize_unwrap = normalize_unwrap

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------

    @staticmethod
    def to_grayscale(img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    @staticmethod
    def mean_intensity(img: np.ndarray) -> float:
        """P = (1 / (h·w)) Σ A(i,j) from the project formula."""
        return float(np.mean(img))

    # ------------------------------------------------------------------
    # Pre-processing  (denoise + local contrast normalization)
    # ------------------------------------------------------------------

    def preprocess(self, gray: np.ndarray) -> np.ndarray:
        """Stabilise the grayscale before any detection.

        Two passes:

        * ``bilateralFilter`` — edge-preserving denoise. Removes sensor
          noise / JPEG artefacts that confuse the contour scorer while
          keeping the pupil and iris boundaries sharp.
        * ``CLAHE`` — adaptive histogram equalization in 8×8 tiles.
          Removes illumination gradients and lifts iris-texture contrast,
          which is the single biggest stability win for cross-image
          matching on MMU-style captures.

        Both passes are on by default. Disable per-instance via the
        ``denoise`` / ``use_clahe`` flags if you need to reproduce the
        pre-CLAHE baseline.
        """
        out = gray
        if self.denoise:
            out = cv2.bilateralFilter(out, d=5,
                                       sigmaColor=20, sigmaSpace=20)
        if self.use_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip,
                tileGridSize=(self.clahe_tile, self.clahe_tile))
            out = clahe.apply(out)
        return out

    def _normalize_texture(self, unwrap: np.ndarray) -> np.ndarray:
        """CLAHE applied directly on the unwrapped iris.

        Even after we equalised the source image, the rubber-sheet unwrap
        usually has a top-to-bottom illumination ramp (the pupil edge is
        in shadow while the iris-sclera edge catches the flash). A final
        local pass on the polar image flattens that ramp so the Gabor
        filter sees pure texture, not lighting.
        """
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip,
            tileGridSize=(self.clahe_tile, self.clahe_tile))
        return clahe.apply(unwrap)

    @staticmethod
    def _quality_score(gray: np.ndarray, pupil: Circle, iris: Circle) -> float:
        """Heuristic 0..1 plausibility score for a segmentation.

        Combines pupil darkness, iris/pupil radius ratio, and how well
        centred the pupil is in the image. Zero ⇒ the segmentation is
        obviously broken (iris ≤ pupil, microscopic pupil, etc.).
        """
        h, w = gray.shape
        if iris.r <= pupil.r + 4 or pupil.r < 5:
            return 0.0
        yy, xx = np.ogrid[:h, :w]
        pupil_disc = (xx - pupil.cx) ** 2 + (yy - pupil.cy) ** 2 <= pupil.r ** 2
        if pupil_disc.sum() < 20:
            return 0.0
        pupil_mean = float(gray[pupil_disc].mean())
        dark_score = max(0.0, min(1.0, (120.0 - pupil_mean) / 80.0))

        ratio = iris.r / max(pupil.r, 1)
        if 2.0 <= ratio <= 4.5:
            ratio_score = 1.0
        elif 1.5 <= ratio < 2.0:
            ratio_score = (ratio - 1.5) / 0.5
        elif 4.5 < ratio <= 6.0:
            ratio_score = 1.0 - (ratio - 4.5) / 1.5
        else:
            ratio_score = 0.0

        cx_norm = abs(pupil.cx - w / 2) / max(w / 2, 1)
        cy_norm = abs(pupil.cy - h / 2) / max(h / 2, 1)
        center_score = max(0.0, 1.0 - max(cx_norm, cy_norm))
        return 0.55 * dark_score + 0.30 * ratio_score + 0.15 * center_score

    def adaptive_threshold(self, img: np.ndarray, x_factor: float) -> float:
        return self.mean_intensity(img) / x_factor

    @staticmethod
    def binarize_below(img: np.ndarray, threshold: float) -> np.ndarray:
        """Dark pixels (below ``threshold``) become 255, others 0."""
        return ((img < threshold).astype(np.uint8)) * 255

    # ------------------------------------------------------------------
    # Pupil detection
    # ------------------------------------------------------------------

    @staticmethod
    def _score_pupil_contour(cnt: np.ndarray, img_shape: tuple[int, int]):
        """Score how pupil-like a contour is. Returns (score, circle) or None."""
        h, w = img_shape
        area = cv2.contourArea(cnt)
        perim = cv2.arcLength(cnt, True)
        if perim < 10 or area < 30:
            return None
        if area > h * w * 0.20:
            return None

        circularity = 4.0 * np.pi * area / (perim * perim)
        if circularity < 0.40:
            return None

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            return None
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        img_cx, img_cy = w / 2.0, h / 2.0
        diag = float(np.hypot(w, h))
        dist_norm = float(np.hypot(cx - img_cx, cy - img_cy)) / diag
        center_bonus = max(0.15, 1.0 - 3.0 * dist_norm)

        radius_area = float(np.sqrt(area / np.pi))
        (_, _), radius_min = cv2.minEnclosingCircle(cnt)
        tendril_penalty = radius_area / max(radius_min, 1.0)

        score = (circularity ** 2) * center_bonus * tendril_penalty * np.sqrt(area)
        return score, Circle(int(round(cx)), int(round(cy)), int(round(radius_area)))

    def _morphology_for_pupil(self, binary: np.ndarray) -> np.ndarray:
        """Close the pupil (fill specular reflection) then open to break
        thin bridges to surrounding eyelashes / brows."""
        h, w = binary.shape
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
        open_size = max(3, min(h, w) // 80)
        if open_size % 2 == 0:
            open_size += 1
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                            (open_size, open_size))
        return cv2.morphologyEx(out, cv2.MORPH_OPEN, k_open)

    def _best_pupil_in(self, cleaned: np.ndarray, img_shape):
        """Pick the most pupil-like contour in a cleaned binary image."""
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_NONE)
        best_score = -1.0
        best_circle: Circle | None = None
        for cnt in contours:
            scored = self._score_pupil_contour(cnt, img_shape)
            if scored is None:
                continue
            score, circle = scored
            if score > best_score:
                best_score = score
                best_circle = circle
        return best_circle, best_score

    def detect_pupil(self, gray: np.ndarray) -> tuple[Circle, np.ndarray]:
        """Find the pupil. Returns the circle and the cleaned binary image."""
        h, w = gray.shape
        threshold = self.adaptive_threshold(gray, self.x_pupil)
        binary = self.binarize_below(gray, threshold)
        cleaned = self._morphology_for_pupil(binary)
        best_circle, _ = self._best_pupil_in(cleaned, (h, w))

        # Threshold sweep fallback: try stricter (darker) thresholds.
        if best_circle is None:
            for x_try in (self.x_pupil * 1.5, self.x_pupil * 2.0,
                          self.x_pupil * 3.0):
                thr = self.adaptive_threshold(gray, x_try)
                tmp = self._morphology_for_pupil(
                    self.binarize_below(gray, thr))
                circle, _ = self._best_pupil_in(tmp, (h, w))
                if circle is not None:
                    return circle, tmp

        if best_circle is None:
            best_circle = Circle(w // 2, h // 2, max(10, min(h, w) // 10))
        return best_circle, cleaned

    # ------------------------------------------------------------------
    # Iris detection
    # ------------------------------------------------------------------

    @staticmethod
    def _iris_gradient_rays(blurred: np.ndarray, cx: int, cy: int,
                             r_min: int, r_max: int) -> list[int]:
        """Cast rays at ±30° around horizontal; return the radius of max
        positive gradient (iris -> sclera) per ray."""
        h, w = blurred.shape
        angle_offsets = np.linspace(-np.pi / 6, np.pi / 6, 7)
        radii: list[int] = []
        for base in (0.0, np.pi):
            for off in angle_offsets:
                theta = base + off
                rs = np.arange(r_min, r_max)
                xs = (cx + rs * np.cos(theta)).astype(int)
                ys = (cy + rs * np.sin(theta)).astype(int)
                valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
                if valid.sum() < 5:
                    continue
                ray = blurred[ys[valid], xs[valid]]
                grad = np.gradient(gaussian_filter1d(ray, sigma=2.0))
                idx = int(np.argmax(grad))
                if grad[idx] <= 0:
                    continue
                radii.append(int(rs[valid][idx]))
        return radii

    @staticmethod
    def _iris_integro_differential(blurred: np.ndarray, cx: int, cy: int,
                                    r_min: int, r_max: int) -> int | None:
        """Daugman integro-differential operator restricted to left/right arcs.

        For each candidate radius r, average the image intensity along the
        circle of radius r centred at (cx, cy), then look for the radius
        where this average jumps upward most sharply.
        """
        h, w = blurred.shape
        ring_angles = np.concatenate([
            np.linspace(-np.pi / 4, np.pi / 4, 40),
            np.linspace(np.pi - np.pi / 4, np.pi + np.pi / 4, 40),
        ])
        cos_a = np.cos(ring_angles)
        sin_a = np.sin(ring_angles)
        sums = np.empty(r_max - r_min, dtype=np.float64)
        for i, r in enumerate(range(r_min, r_max)):
            xs = (cx + r * cos_a).astype(int)
            ys = (cy + r * sin_a).astype(int)
            valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if valid.sum() < ring_angles.size * 0.5:
                sums[i] = np.nan
                continue
            sums[i] = float(blurred[ys[valid], xs[valid]].mean())
        sums_filled = np.where(np.isnan(sums), np.nanmean(sums), sums)
        diff = np.gradient(gaussian_filter1d(sums_filled, sigma=2.0))
        idx = int(np.argmax(diff))
        if diff[idx] <= 0:
            return None
        return r_min + idx

    def detect_iris(
        self,
        gray: np.ndarray,
        pupil: Circle,
        search_margin: int = 5,
    ) -> tuple[Circle, np.ndarray]:
        """Find the iris outer boundary; centre is shared with the pupil."""
        h, w = gray.shape
        cx, cy = pupil.cx, pupil.cy

        # For visualisation only.
        threshold = self.adaptive_threshold(gray, self.x_iris)
        binary = self.binarize_below(gray, threshold)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)

        # Plausible radius bounds: iris is roughly 2–4.5× pupil radius.
        r_min = max(pupil.r + search_margin, int(pupil.r * 1.6))
        r_max_geom = min(cx, w - cx, cy, h - cy) - 2
        r_max = min(r_max_geom, int(pupil.r * 5.5))
        if r_max <= r_min + 4:
            return Circle(cx, cy, max(r_min, int(pupil.r * 2.5))), binary

        blurred = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float64)
        gradient_radii = self._iris_gradient_rays(blurred, cx, cy,
                                                   r_min, r_max)
        daugman_radius = self._iris_integro_differential(blurred, cx, cy,
                                                          r_min, r_max)

        candidates: list[int] = []
        if gradient_radii:
            candidates.append(int(np.median(gradient_radii)))
        if daugman_radius is not None:
            candidates.append(int(daugman_radius))

        if not candidates:
            iris_radius = int(pupil.r * 3.0)
        elif len(candidates) == 1:
            iris_radius = candidates[0]
        else:
            a, b = candidates
            if abs(a - b) / max(a, b) < 0.15:
                iris_radius = (a + b) // 2
            else:
                iris_radius = candidates[-1]

        iris_radius = max(r_min, min(r_max, iris_radius))
        return Circle(cx, cy, iris_radius), binary

    # ------------------------------------------------------------------
    # Rubber-sheet unwrap
    # ------------------------------------------------------------------

    def unwrap_iris(
        self,
        gray: np.ndarray,
        pupil: Circle,
        iris: Circle,
    ) -> np.ndarray:
        """Map the annular iris to a (unwrap_h × unwrap_w) rectangle."""
        thetas = np.linspace(0.0, 2.0 * np.pi, self.unwrap_w, endpoint=False)
        rs = np.linspace(0.0, 1.0, self.unwrap_h)
        cos_t = np.cos(thetas)
        sin_t = np.sin(thetas)

        cx, cy = pupil.cx, pupil.cy
        rr = (pupil.r + (iris.r - pupil.r) * rs)[:, None]
        xs = (cx + rr * cos_t[None, :]).astype(np.float32)
        ys = (cy + rr * sin_t[None, :]).astype(np.float32)
        return cv2.remap(gray, xs, ys,
                         interpolation=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    # ------------------------------------------------------------------
    # End-to-end
    # ------------------------------------------------------------------

    def segment(self, img: np.ndarray) -> SegmentationResult:
        gray_raw = self.to_grayscale(img)
        gray = self.preprocess(gray_raw)
        pupil, pupil_bin = self.detect_pupil(gray)
        iris, iris_bin = self.detect_iris(gray, pupil)
        unwrapped = self.unwrap_iris(gray, pupil, iris)
        if self.normalize_unwrap:
            unwrapped = self._normalize_texture(unwrapped)
        quality = self._quality_score(gray, pupil, iris)
        return SegmentationResult(
            gray=gray,
            pupil_binary=pupil_bin,
            iris_binary=iris_bin,
            pupil=pupil,
            iris=iris,
            unwrapped=unwrapped,
            quality=quality,
            gray_raw=gray_raw,
        )


# ===========================================================================
# Encoder
# ===========================================================================

class IrisEncoder:
    """Build a binary iris code from the unwrapped iris using 2-D Gabor wavelets.

    Notes on σ
    ----------
    The angular envelope width σ_θ is tied to the carrier wavelength
    λ = 1/f.  The reference OpenIRIS GaborFilter uses σ_φ ≈ λ/4 (e.g.
    σ_φ=7 at λ=28, σ_φ=2 at λ=8), giving a broadband filter whose
    envelope spans well under one wavelength so neighbouring angular
    samples stay (mostly) independent.  We follow that convention:
    ``σ_θ = 1 / (4·f)`` (≈ 2.5 px at f = 0.10).

    An earlier version used ``σ_θ = π/(2·f)`` (≈ 15.7 px), ~6× too wide.
    That envelope averaged ~3 wavelengths together, so adjacent code
    bits became near-duplicates: the effective bit count collapsed and
    imposter Hamming distance fell from ~0.5 toward ~0.38, wrecking the
    genuine/imposter separation.  Zero-mean (Morlet) correction is still
    applied so the kernel is exactly DC-free.

    Anisotropic envelope
    --------------------
    The Gaussian is split into σ_θ (angular) and σ_r (radial).  σ_r
    defaults to 6 rows (matching the reference σ_ρ≈6) so the kernel
    integrates a little radial context while still fitting the unwrap.
    """

    def __init__(
        self,
        num_bands: int = 8,
        samples_per_band: int = 64,
        f: float = 0.09,
        sigma_theta: float | None = None,
        sigma_r: float | None = None,
        eyelid_k_bright: float = 1.8,
        eyelid_k_dark: float = 2.8,
        specular_abs: float | None = 250.0,
    ):
        self.num_bands = num_bands
        self.samples_per_band = samples_per_band
        self.f = f
        # σ_θ = λ/4 = 1/(4f), the reference OpenIRIS Gabor convention.
        self.sigma_theta = (sigma_theta if sigma_theta is not None
                             else 1.0 / (4.0 * f))
        # σ_r tuned to 4 rows on MMU (was 6): a slightly tighter radial
        # envelope keeps adjacent bands more independent and lowered EER in
        # the parameter sweep (see raport, sec. "Dobór parametrów").
        self.sigma_r = sigma_r if sigma_r is not None else 4.0
        # Eyelid detector sensitivity, in MAD-scaled sigmas above/below the
        # inner-iris reference: bright = eyelid skin / sclera, dark = lashes.
        self.eyelid_k_bright = eyelid_k_bright
        self.eyelid_k_dark = eyelid_k_dark
        # Absolute cutoff for saturated specular highlights (flash dot).
        self.specular_abs = specular_abs

    @property
    def sigma(self) -> float:
        """Backwards-compatible alias for the angular σ."""
        return self.sigma_theta

    @staticmethod
    def gabor_kernel(
        f: float,
        sigma_theta: float,
        sigma_r: float | None = None,
        ksize: tuple[int, int] | int | None = None,
    ) -> np.ndarray:
        """Complex 2-D Gabor kernel oriented along the angular (x) axis,
        with explicit zero-mean correction (Morlet wavelet)."""
        if sigma_r is None:
            sigma_r = sigma_theta
        if ksize is None:
            kx = min(int(6 * sigma_theta) | 1, 121)
            ky = min(int(6 * sigma_r) | 1, 31)
        elif isinstance(ksize, int):
            kx = ky = ksize
        else:
            ky, kx = ksize
        if kx % 2 == 0:
            kx += 1
        if ky % 2 == 0:
            ky += 1

        half_x, half_y = kx // 2, ky // 2
        y, x = np.mgrid[-half_y:half_y + 1, -half_x:half_x + 1].astype(np.float64)
        gauss = np.exp(-(x ** 2) / (2.0 * sigma_theta ** 2)
                        - (y ** 2) / (2.0 * sigma_r ** 2))
        wave = np.exp(1j * 2.0 * np.pi * f * x)
        kernel = gauss * wave
        # Morlet correction: enforce zero-mean so the kernel responds to
        # texture rather than to local mean brightness.
        kernel -= kernel.real.mean() + 1j * kernel.imag.mean()
        return kernel

    def kernel(self) -> np.ndarray:
        """Convenience: the Gabor kernel this encoder will use."""
        return self.gabor_kernel(self.f, self.sigma_theta, self.sigma_r)

    def gabor_response(self, unwrapped: np.ndarray) -> np.ndarray:
        """Convolve the unwrapped iris with the Gabor kernel, with the
        angular axis treated as periodic (horizontal wrap-around)."""
        kernel = self.kernel()
        half_kx = kernel.shape[1] // 2
        img = unwrapped.astype(np.float64)
        padded = np.hstack([img[:, -half_kx:], img, img[:, :half_kx]])
        h, w = unwrapped.shape
        return convolve2d(padded, kernel, mode="same")[:, half_kx:half_kx + w]

    def occlusion_mask(self, unwrapped: np.ndarray) -> np.ndarray:
        """Keep-mask (True = real iris texture, usable for encoding).

        Rejects saturated specular highlights only (see
        :func:`_detect_specular`). Eyelid occlusion is *geometric*: fitting
        the lid parabolas (Adam et al.; see :func:`_localize_eyelids`) needs
        the segmented pupil / iris circles, which a bare unwrapped image does
        not carry. The pipeline therefore builds the eyelid mask in
        :func:`unwrap_masks` and folds it in through
        ``encode(..., extra_mask=...)``. The legacy polar detector
        (:func:`_detect_eyelid`) is no longer applied here.
        """
        return ~_detect_specular(unwrapped, self.specular_abs)

    def encode(
        self,
        unwrapped: np.ndarray,
        extra_mask: np.ndarray | None = None,
    ) -> IrisCode:
        """Generate the binary iris code (2 bits per sample).

        ``extra_mask`` is an optional 2-D boolean validity mask shaped
        like ``unwrapped`` (True = usable pixel). It is AND-ed with the
        built-in eyelid / specular mask, so callers can plug in additional
        rejections such as "sample landed outside the source image". See
        :func:`unwrap_masks` for a ready-made multi-layer mask.
        """
        h, w = unwrapped.shape
        band_height = h // self.num_bands
        response = self.gabor_response(unwrapped)
        # Eyelid / eyelash boundary + specular highlights (True = real iris).
        keep = self.occlusion_mask(unwrapped)

        bits: list[int] = []
        mask_bits: list[int] = []
        for b in range(self.num_bands):
            y_pos = min(b * band_height + band_height // 2, h - 1)
            sample_xs = np.linspace(0, w, self.samples_per_band,
                                     endpoint=False).astype(int)
            row = response[y_pos]
            samples = row[sample_xs]
            valid = keep[y_pos, sample_xs]
            if extra_mask is not None:
                valid = valid & extra_mask[y_pos, sample_xs].astype(bool)

            real_bits = (samples.real > 0).astype(np.uint8)
            imag_bits = (samples.imag > 0).astype(np.uint8)

            # Interleaved layout: Re0, Im0, Re1, Im1, ...
            band_bits = np.column_stack([real_bits, imag_bits]).ravel()
            band_mask = np.repeat(valid.astype(np.uint8), 2)

            bits.extend(band_bits)
            mask_bits.extend(band_mask)

        return IrisCode(
            bits=np.asarray(bits, dtype=np.uint8),
            mask=np.asarray(mask_bits, dtype=np.uint8),
            shape=(self.num_bands, self.samples_per_band * 2),
        )


# ===========================================================================
# Matcher
# ===========================================================================

class IrisMatcher:
    """Compare two iris codes via rotation-tolerant normalised Hamming distance."""

    def __init__(self, max_shift: int = 8, threshold: float = 0.34):
        # max_shift counts *angular samples*: with 64 samples per 360°,
        # one shift ≈ 5.6°, so ±8 ≈ ±45° of rotation tolerance — already
        # generous for head tilt. The previous ±16 (±90°) let imposters
        # find a spurious best alignment, pulling their Hamming distance
        # down and shrinking the gap to genuines. threshold sits near the
        # measured EER (~0.33 on MMU) instead of the old 0.35.
        self.max_shift = max_shift
        self.threshold = threshold

    def hamming_distance(self, a: IrisCode, b: IrisCode) -> float:
        if a.bits.shape != b.bits.shape:
            raise ValueError("iris codes have different shapes")
        num_bands, cols = a.shape
        bits_a = a.bits.reshape(num_bands, cols)
        bits_b = b.bits.reshape(num_bands, cols)
        mask_a = a.mask.reshape(num_bands, cols)
        mask_b = b.mask.reshape(num_bands, cols)

        best = 1.0
        for shift in range(-self.max_shift, self.max_shift + 1):
            # shift in pairs of columns so real/imag bits stay paired
            rolled = np.roll(bits_b, shift * 2, axis=1)
            rolled_mask = np.roll(mask_b, shift * 2, axis=1)
            joint = mask_a & rolled_mask
            valid = int(joint.sum())
            if valid == 0:
                continue
            diff = (bits_a ^ rolled) & joint
            d = float(diff.sum()) / valid
            if d < best:
                best = d
        return best

    def distance_per_shift(self, a: IrisCode, b: IrisCode) -> np.ndarray:
        """Return the Hamming distance at every shift in [-max_shift, +max_shift].
        Useful for visualising rotation tolerance."""
        ds = np.full(2 * self.max_shift + 1, 1.0)
        if a.bits.shape != b.bits.shape:
            return ds
        num_bands, cols = a.shape
        bits_a = a.bits.reshape(num_bands, cols)
        bits_b = b.bits.reshape(num_bands, cols)
        mask_a = a.mask.reshape(num_bands, cols)
        mask_b = b.mask.reshape(num_bands, cols)
        for i, shift in enumerate(range(-self.max_shift, self.max_shift + 1)):
            rolled = np.roll(bits_b, shift * 2, axis=1)
            rolled_mask = np.roll(mask_b, shift * 2, axis=1)
            joint = mask_a & rolled_mask
            valid = int(joint.sum())
            if valid == 0:
                continue
            ds[i] = float(((bits_a ^ rolled) & joint).sum()) / valid
        return ds

    def is_same(self, a: IrisCode, b: IrisCode) -> bool:
        return self.hamming_distance(a, b) < self.threshold

    def match(self, a: IrisCode, b: IrisCode) -> tuple[float, bool]:
        d = self.hamming_distance(a, b)
        return d, d < self.threshold


# ===========================================================================
# Pipeline
# ===========================================================================

class IrisRecognitionPipeline:
    """End-to-end driver tying the three stages together."""

    def __init__(
        self,
        segmenter: IrisSegmenter | None = None,
        encoder: IrisEncoder | None = None,
        matcher: IrisMatcher | None = None,
    ):
        self.segmenter = segmenter or IrisSegmenter()
        self.encoder = encoder or IrisEncoder()
        self.matcher = matcher or IrisMatcher()

    def process(self, img: np.ndarray) -> tuple[SegmentationResult, IrisCode]:
        seg = self.segmenter.segment(img)
        # Compute the multi-layer occlusion mask once per image and feed it
        # into the encoder so the iris code only carries bits taken from
        # real iris texture. Without this the eyelid / eyelash boundary,
        # specular highlights, and any out-of-image samples would all
        # contribute random bits and flatten the genuine/imposter
        # separation.
        masks = unwrap_masks(seg)
        code = self.encoder.encode(seg.unwrapped, extra_mask=masks["combined"])
        return seg, code

    def process_path(self, path) -> tuple[SegmentationResult, IrisCode]:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        return self.process(img)

    def compare(self, img_a: np.ndarray, img_b: np.ndarray) -> tuple[float, bool]:
        _, code_a = self.process(img_a)
        _, code_b = self.process(img_b)
        return self.matcher.match(code_a, code_b)


# ===========================================================================
# Backwards-compatible module-level helpers (used by gui.py / evaluate.py)
# ===========================================================================

def to_grayscale(img: np.ndarray) -> np.ndarray:
    return IrisSegmenter.to_grayscale(img)


def segment(
    img: np.ndarray,
    x_pupil: float = 3.0,
    x_iris: float = 1.4,
    unwrap_h: int = 64,
    unwrap_w: int = 360,
) -> SegmentationResult:
    return IrisSegmenter(
        x_pupil=x_pupil, x_iris=x_iris,
        unwrap_h=unwrap_h, unwrap_w=unwrap_w,
    ).segment(img)


def encode_iris(
    unwrapped: np.ndarray,
    num_bands: int = 8,
    samples_per_band: int = 64,
    f: float = 0.10,
) -> IrisCode:
    return IrisEncoder(
        num_bands=num_bands,
        samples_per_band=samples_per_band,
        f=f,
    ).encode(unwrapped)


def hamming_distance(a: IrisCode, b: IrisCode, max_shift: int = 8) -> float:
    return IrisMatcher(max_shift=max_shift).hamming_distance(a, b)


def unwrap_masks(
    seg: SegmentationResult,
    k_bright: float = 1.8,
    k_dark: float = 2.8,
    specular_abs: float | None = 250.0,
) -> dict[str, np.ndarray]:
    """Per-pixel validity masks for the unwrapped iris (True = usable).

    Returned dict keys:

    ``eyelid``
        False where a detected eyelid occludes the ring. The upper / lower
        lids are localized in the source image as parabolic arcs (Adam et
        al.'s method; see :func:`_localize_eyelids`) and a pixel is rejected
        only where it falls on the covered side of a lid that genuinely
        overlaps the iris — so clean iris away from the lids stays valid.
    ``specular``
        False at saturated specular highlights (the flash dot), threshold
        ``specular_abs``. See :func:`_detect_specular`.
    ``inside_image``
        False where the rubber-sheet sample location ``(x, y)`` falls
        outside the source image — those unwrap pixels were filled by
        ``BORDER_REPLICATE`` and carry no real iris information.
    ``combined``
        AND of all of the above.

    ``specular`` shares the detector used inside :meth:`IrisEncoder.encode`.
    The eyelid layer needs the full segmentation geometry, so pass
    ``combined`` as the ``extra_mask`` argument during pipeline encoding.
    ``k_bright`` / ``k_dark`` are accepted for backward compatibility but no
    longer used — they tuned the retired polar detector
    (:func:`_detect_eyelid`).
    """
    unwrapped = seg.unwrapped

    # ---- Eyelid (legacy polar boundary detector) ----------------------
    # Reverted from the parabolic Adam et al. localizer back to the simpler
    # polar outlier detector: on MMU it tracks the lid well enough and gives
    # better recognition (lower EER / higher d') than the parabola fit, which
    # over-masked clean iris on this dataset. See :func:`_detect_eyelid`.
    eyelid = ~_detect_eyelid(unwrapped, k_bright=k_bright, k_dark=k_dark)
    specular = ~_detect_specular(unwrapped, specular_abs)

    # ---- Out-of-image samples -----------------------------------------
    xs, ys = _unwrap_sample_coordinates(seg)
    img_h, img_w = seg.gray.shape
    inside_image = (xs >= 0) & (xs < img_w) & (ys >= 0) & (ys < img_h)

    combined = eyelid & specular & inside_image

    return dict(
        eyelid=eyelid,
        specular=specular,
        inside_image=inside_image,
        combined=combined,
    )


def process_image(
    path,
    x_pupil: float = 3.0,
    x_iris: float = 1.4,
    f: float = 0.09,
    num_bands: int = 8,
    samples_per_band: int = 64,
) -> tuple[SegmentationResult, IrisCode]:
    pipe = IrisRecognitionPipeline(
        segmenter=IrisSegmenter(x_pupil=x_pupil, x_iris=x_iris),
        encoder=IrisEncoder(num_bands=num_bands,
                             samples_per_band=samples_per_band, f=f),
    )
    return pipe.process_path(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _draw_overlay(seg: SegmentationResult) -> np.ndarray:
    canvas = cv2.cvtColor(seg.gray, cv2.COLOR_GRAY2BGR)
    cv2.circle(canvas, (seg.iris.cx, seg.iris.cy), seg.iris.r, (0, 0, 255), 2)
    cv2.circle(canvas, (seg.pupil.cx, seg.pupil.cy), seg.pupil.r, (0, 255, 0), 2)
    cv2.drawMarker(canvas, (seg.pupil.cx, seg.pupil.cy),
                   (255, 0, 0), cv2.MARKER_CROSS, 12, 2)
    return canvas


def _cli(args: Iterable[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Iris recognition pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("segment", help="Run segmentation on one image.")
    s.add_argument("image")
    s.add_argument("--out", default="out")
    s.add_argument("--xp", type=float, default=3.0)
    s.add_argument("--xi", type=float, default=1.4)

    c = sub.add_parser("compare", help="Compare two iris images.")
    c.add_argument("image_a")
    c.add_argument("image_b")
    c.add_argument("--xp", type=float, default=3.0)
    c.add_argument("--xi", type=float, default=1.4)
    c.add_argument("--f", type=float, default=0.10)

    ns = parser.parse_args(list(args))

    if ns.cmd == "segment":
        pipe = IrisRecognitionPipeline(
            segmenter=IrisSegmenter(x_pupil=ns.xp, x_iris=ns.xi))
        seg, code = pipe.process_path(ns.image)
        out_dir = Path(ns.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "overlay.png"), _draw_overlay(seg))
        cv2.imwrite(str(out_dir / "pupil_binary.png"), seg.pupil_binary)
        cv2.imwrite(str(out_dir / "iris_binary.png"), seg.iris_binary)
        cv2.imwrite(str(out_dir / "unwrapped.png"), seg.unwrapped)
        print(f"pupil  centre=({seg.pupil.cx},{seg.pupil.cy}) r={seg.pupil.r}")
        print(f"iris   centre=({seg.iris.cx},{seg.iris.cy})  r={seg.iris.r}")
        print(f"code   bits={code.bits.size} valid={int(code.mask.sum())}")
        return 0

    if ns.cmd == "compare":
        pipe = IrisRecognitionPipeline(
            segmenter=IrisSegmenter(x_pupil=ns.xp, x_iris=ns.xi),
            encoder=IrisEncoder(f=ns.f),
        )
        _, code_a = pipe.process_path(ns.image_a)
        _, code_b = pipe.process_path(ns.image_b)
        d, same = pipe.matcher.match(code_a, code_b)
        verdict = "SAME EYE" if same else "DIFFERENT"
        print(f"normalised hamming distance = {d:.4f}  ->  {verdict}")
        return 0

    return 1


if __name__ == "__main__":
    import sys
    sys.exit(_cli(sys.argv[1:]))
