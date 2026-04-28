"""Batch evaluation on the MMU Iris Dataset.

Expected layout: each *eye* (not subject) is one group. The default uses
the first two path components under the dataset root as the group id,
which matches the standard MMU1 layout where ``MMU/<subject>/<eye>/`` is
one unique iris:

    MMU/
      001/
        left/*.bmp     <-- group "001/left"
        right/*.bmp    <-- group "001/right"
      002/
        ...

Left and right irises of the same person are biologically independent,
so they must NOT be grouped together — doing so contaminates the
genuine distribution with cross-eye (true imposter) pairs.

If your dataset is flatter (one folder per iris), pass ``--group-depth 1``.
For deeper layouts use a larger value.

Usage:
    python evaluate.py path/to/MMU --xp 3.0 --xi 1.4 --f 0.10 --threshold 0.35
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from pathlib import Path

import numpy as np

import iris_recognition as ir


IMG_EXTS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def subject_of(path: Path, root: Path, depth: int = 2) -> str:
    """Group id = first ``depth`` directory components under root.

    With depth=2 (the default), ``MMU/001/left/aeval1.bmp`` -> ``"001/left"``,
    so left and right eyes are correctly treated as separate irises.
    Falls back to fewer parts if the path is shallower than ``depth``.
    """
    rel = path.relative_to(root)
    parts = rel.parts[:-1]  # drop filename
    if not parts:
        return "?"
    use = parts[:max(1, depth)]
    return "/".join(use)


def collect(root: Path, depth: int = 2) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            groups.setdefault(subject_of(p, root, depth), []).append(p)
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description="MMU iris benchmark")
    parser.add_argument("dataset", help="Path to the MMU dataset root.")
    parser.add_argument("--xp", type=float, default=3.0)
    parser.add_argument("--xi", type=float, default=1.4)
    parser.add_argument("--f", type=float, default=0.09)
    parser.add_argument("--bands", type=int, default=8)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.34,
                        help="Decision threshold for FAR/FRR (low-FAR operating point on MMU).")
    parser.add_argument("--max-subjects", type=int, default=0,
                        help="Limit number of groups (0 = all).")
    parser.add_argument("--group-depth", type=int, default=2,
                        help="Directory depth that identifies a unique iris "
                             "(2 = subject/eye, 1 = subject only).")
    parser.add_argument("--min-quality", type=float, default=0.0,
                        help="Drop images whose segmentation quality "
                             "(0..1) falls below this value.")
    parser.add_argument("--out", default="results.csv")
    args = parser.parse_args()

    root = Path(args.dataset)
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    groups = collect(root, depth=args.group_depth)
    if args.max_subjects:
        groups = dict(list(groups.items())[:args.max_subjects])
    if not groups:
        raise SystemExit("No images found.")

    sample_groups = list(groups.keys())[:3]
    print(f"Grouping by {args.group_depth} path component(s). "
          f"Example group ids: {sample_groups}")
    print(f"Encoding {sum(len(v) for v in groups.values())} images "
          f"across {len(groups)} groups...")
    t0 = time.time()
    codes: list[tuple[str, Path, ir.IrisCode]] = []
    qualities: list[float] = []
    failed = 0
    dropped = 0
    for subj, paths in groups.items():
        for p in paths:
            try:
                seg, code = ir.process_image(
                    p, x_pupil=args.xp, x_iris=args.xi, f=args.f,
                    num_bands=args.bands, samples_per_band=args.samples,
                )
            except Exception as exc:
                failed += 1
                print(f"  ! {p}: {exc}")
                continue
            qualities.append(seg.quality)
            if seg.quality < args.min_quality:
                dropped += 1
                continue
            codes.append((subj, p, code))
    print(f"Encoded {len(codes)} images in {time.time()-t0:.1f}s "
          f"({failed} failures, {dropped} dropped for quality < {args.min_quality:.2f})")
    if qualities:
        q = np.asarray(qualities)
        print(f"Segmentation quality: mean={q.mean():.3f}  "
              f"min={q.min():.3f}  median={np.median(q):.3f}")

    genuine: list[float] = []
    imposter: list[float] = []
    rows = []
    for (sa, pa, ca), (sb, pb, cb) in itertools.combinations(codes, 2):
        d = ir.hamming_distance(ca, cb)
        same = sa == sb
        (genuine if same else imposter).append(d)
        rows.append((sa, pa.name, sb, pb.name, d, "genuine" if same else "imposter"))

    def stats(name, arr):
        if not arr:
            print(f"  {name}: (no pairs)")
            return
        a = np.asarray(arr)
        print(f"  {name}: n={a.size}  mean={a.mean():.4f}  std={a.std():.4f}  "
              f"min={a.min():.4f}  max={a.max():.4f}")

    print("\n--- Distance distributions ---")
    stats("genuine ", genuine)
    stats("imposter", imposter)

    if genuine and imposter:
        gen_arr = np.asarray(genuine)
        imp_arr = np.asarray(imposter)
        sweep = sorted({args.threshold, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40})
        print("\nFAR/FRR sweep:")
        print(f"  {'threshold':>10}  {'FRR':>8}  {'FAR':>8}")
        for t in sweep:
            frr = float((gen_arr >= t).mean())
            far = float((imp_arr < t).mean())
            mark = "  <-- chosen" if abs(t - args.threshold) < 1e-9 else ""
            print(f"  {t:>10.3f}  {frr:>7.3%}  {far:>7.3%}{mark}")

        # Equal-error rate: scan a fine grid, find the threshold where
        # FAR and FRR cross. d' is the standard "decidability" metric —
        # how many σ separate the two distributions.
        
        fine = np.linspace(0.20, 0.50, 601)
        frrs = np.asarray([float((gen_arr >= t).mean()) for t in fine])
        fars = np.asarray([float((imp_arr <  t).mean()) for t in fine])
        eer_idx = int(np.argmin(np.abs(frrs - fars)))
        eer_t = float(fine[eer_idx])
        eer = float((frrs[eer_idx] + fars[eer_idx]) / 2.0)
        denom = float(np.sqrt(0.5 * (gen_arr.var() + imp_arr.var())))
        dprime = float(abs(imp_arr.mean() - gen_arr.mean()) / denom) if denom else 0.0
        acc = float(((gen_arr < args.threshold).sum() +
                     (imp_arr >= args.threshold).sum()) /
                    (gen_arr.size + imp_arr.size))
        print(f"\nEER = {eer:.3%}  at threshold {eer_t:.3f}")
        print(f"d'  = {dprime:.3f}  (separation between distributions, in std devs)")
        print(f"Accuracy at chosen threshold {args.threshold:.3f}: {acc:.3%}")

    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["subject_a", "image_a", "subject_b", "image_b",
                    "hamming", "kind"])
        w.writerows(rows)
    print(f"\nPairwise distances written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
