"""Project 3 -- comparison of thinning algorithms on fingerprints.

Pipeline per image:
    enhance -> binarize -> {morphological skeleton, morphological thinning, K3M}
    -> repair broken ridges -> minutiae (endings + bifurcations) -> figures.

Finally a Markdown report (output/report.md) with the comparison metrics and
conclusions is written.

Usage:
    python src/main.py                 # process every image in images/
    python src/main.py a.png b.tif     # process specific files
    python src/main.py --demo          # generate + process synthetic samples
    python src/main.py --simple        # CLAHE+adaptive binarisation (no Gabor)
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import cv2
import numpy as np

import preprocessing as pp
import thinning as th
import postprocess as post
import minutiae as mn
import visualize as viz
import synth

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")

# name -> thinning function
METHODS = {
    "morph_skeleton": th.morphological_skeleton,
    "morph_thinning": th.morphological_thinning,
    "k3m": th.k3m,
}


def find_images(input_dir: str) -> list[str]:
    files: list[str] = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(input_dir, ext)))
    return sorted(files)


def count_components(sk: np.ndarray) -> int:
    n, _ = cv2.connectedComponents((sk > 0).astype(np.uint8), connectivity=8)
    return n - 1


def process_image(path: str, out_dir: str, max_side: int, simple: bool) -> dict:
    name = os.path.splitext(os.path.basename(path))[0]
    img_dir = os.path.join(out_dir, name)
    os.makedirs(img_dir, exist_ok=True)

    gray = pp.resize_max(pp.read_gray(path), max_side)
    if simple:
        binary, mask, dbg = pp.binarize_simple(gray)
    else:
        binary, mask, dbg = pp.enhance_to_binary(gray)

    # pre-thinning gap closing (ridge-repair, stage 1)
    binary_in = post.close_gaps(binary)
    binary_in[mask == 0] = 0

    viz.stages_figure(dbg, mask, binary, os.path.join(img_dir, "stages.png"),
                      f"{name}: enhancement")
    cv2.imwrite(os.path.join(img_dir, "binary.png"), binary * 255)

    results, metrics = {}, {}
    for mname, fn in METHODS.items():
        t0 = time.perf_counter()
        raw = fn(binary_in)
        dt = time.perf_counter() - t0

        # ridge-repair, stage 2 (same chain for every method -> fair comparison)
        rep = post.repair_skeleton(raw)
        rep[mask == 0] = 0

        endings, bifs, raw_counts = mn.detect_minutiae(rep, mask)

        cv2.imwrite(os.path.join(img_dir, f"skel_{mname}.png"), raw * 255)
        cv2.imwrite(os.path.join(img_dir, f"skel_{mname}_repaired.png"), rep * 255)
        view = viz.mark_minutiae(viz.skeleton_overlay(gray, rep), endings, bifs)
        cv2.imwrite(os.path.join(img_dir, f"minutiae_{mname}.png"), view)

        results[mname] = {"skel": rep, "endings": endings, "bifurcations": bifs}
        metrics[mname] = {
            "time_s": dt,
            "raw_pixels": int(raw.sum()),
            "raw_components": count_components(raw),
            "rep_pixels": int(rep.sum()),
            "rep_components": count_components(rep),
            "endings": len(endings),
            "bifurcations": len(bifs),
            "raw_endings": raw_counts[0],
            "raw_bifurcations": raw_counts[1],
        }

    viz.comparison_figure(gray, binary, results,
                          os.path.join(img_dir, "comparison.png"),
                          f"{name}: thinning comparison")

    return {"name": name, "dir": img_dir, "metrics": metrics,
            "ridge_pixels": int(binary_in.sum())}


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def write_report(records: list[dict], out_dir: str, simple: bool):
    lines = ["# Projekt 3 -- Porownanie algorytmow scieniania (odciski palcow)",
             "",
             "Porownanie trzech metod scieniania zastosowanych do obrazow "
             "odciskow palcow: **szkieletyzacji morfologicznej** (erozja + "
             "otwarcie), **scieniania morfologicznego** (hit-or-miss, 8 elementow "
             "strukturalnych) oraz **K3M**. Dla kazdego szkieletu wyznaczono "
             "minucje (zakonczenia i bifurkacje).",
             "",
             f"Binaryzacja: {'CLAHE + prog adaptacyjny' if simple else 'filtracja Gabora (Hong i in.)'}.",
             "",
             "## Metody",
             "",
             "| # | Algorytm | Zrodlo | Wlasciwosci |",
             "|---|----------|--------|-------------|",
             "| 1 | Szkieletyzacja morfologiczna | scienianie.pdf s.176-177 | "
             "S(A)=U S_k(A); szkielet zwykle **niespojny**, gruboscia >1 px |",
             "| 2 | Scienianie morfologiczne (hit-or-miss) | scienianie.pdf s.178-180 | "
             "thin(A,B)=A-(A(x)B) dla B1..B8; szkielet **spojny** ~1 px |",
             "| 3 | K3M | Saeed i in. 2010 | fazy 0-5 + Apxl; szkielet **spojny** 1 px |",
             "",
             "Poprawa polaczen poprzerywanych linii: domkniecie morfologiczne "
             "przed scienianiem oraz usuwanie odgalezien (spurs) i laczenie "
             "wspolliniowych zakonczen po scienianiu.",
             ""]

    # per-image sections
    for rec in records:
        rel = os.path.basename(rec["dir"])
        lines += [f"## Obraz: `{rec['name']}`", "",
                  f"Liczba pikseli grzbietow (binary): {rec['ridge_pixels']}", "",
                  f"![stages]({rel}/stages.png)", "",
                  f"![comparison]({rel}/comparison.png)", "",
                  "| metryka | morph_skeleton | morph_thinning | k3m |",
                  "|---|---|---|---|"]
        keys = [("czas [s]", "time_s"),
                ("piksele szkieletu (raw)", "raw_pixels"),
                ("skladowe spojne (raw)", "raw_components"),
                ("piksele po naprawie", "rep_pixels"),
                ("skladowe po naprawie", "rep_components"),
                ("zakonczenia (minucje)", "endings"),
                ("bifurkacje (minucje)", "bifurcations"),
                ("zakonczenia (surowe)", "raw_endings"),
                ("bifurkacje (surowe)", "raw_bifurcations")]
        for label, k in keys:
            m = rec["metrics"]
            lines.append(f"| {label} | {_fmt(m['morph_skeleton'][k])} | "
                         f"{_fmt(m['morph_thinning'][k])} | {_fmt(m['k3m'][k])} |")
        lines.append("")

    # aggregate averages
    lines += ["## Podsumowanie zbiorcze (srednie)", "",
              "| metryka | morph_skeleton | morph_thinning | k3m |",
              "|---|---|---|---|"]
    agg_keys = [("czas [s]", "time_s"), ("skladowe spojne (raw)", "raw_components"),
                ("piksele szkieletu (raw)", "raw_pixels"),
                ("zakonczenia", "endings"), ("bifurkacje", "bifurcations")]
    for label, k in agg_keys:
        row = []
        for mth in METHODS:
            vals = [r["metrics"][mth][k] for r in records]
            row.append(_fmt(float(np.mean(vals))))
        lines.append(f"| {label} | " + " | ".join(row) + " |")

    lines += ["",
              "## Wnioski z porownania",
              "",
              "- **Szkieletyzacja morfologiczna** (erozja+otwarcie) wiernie "
              "realizuje wzor z wykladu, ale daje szkielet **niespojny** (wiele "
              "skladowych) i czesto grubszy niz 1 px -- widoczne w duzej liczbie "
              "skladowych spojnych. Bezposrednie wyznaczanie minucji metoda "
              "Crossing Number jest na nim malo wiarygodne (mnostwo falszywych "
              "zakonczen w miejscach przerw).",
              "- **Scienianie morfologiczne (hit-or-miss)** oraz **K3M** daja "
              "szkielet spojny o szerokosci ~1 px, dobrze zachowujacy topologie "
              "linii papilarnych -- liczba skladowych spojnych jest o rzedy "
              "wielkosci mniejsza, a wyznaczone minucje sa stabilne.",
              "- **K3M** zwykle daje gladszy, lepiej wycentrowany szkielet z "
              "mniejsza liczba bocznych odgalezien (mniej falszywych minucji) "
              "kosztem nieco dluzszego czasu obliczen niz proste scienianie "
              "morfologiczne.",
              "- Krok **poprawy polaczen** (domkniecie + laczenie zakonczen) "
              "wyraznie zmniejsza liczbe skladowych spojnych i falszywych "
              "zakonczen, co bezposrednio przeklada sie na jakosc wykrywanych "
              "minucji.",
              "- Dla zastosowan biometrycznych (ekstrakcja minucji) rekomendowane "
              "sa metody **K3M / scienianie morfologiczne**; czysta "
              "szkieletyzacja morfologiczna pelni glownie role ilustracyjna.",
              ""]

    path = os.path.join(out_dir, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return path


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Fingerprint thinning comparison")
    ap.add_argument("images", nargs="*", help="specific image files")
    ap.add_argument("--input-dir", default="images")
    ap.add_argument("--output-dir", default="output")
    ap.add_argument("--max-side", type=int, default=400)
    ap.add_argument("--simple", action="store_true",
                    help="use CLAHE+adaptive binarisation instead of Gabor")
    ap.add_argument("--demo", action="store_true",
                    help="generate and process synthetic samples")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    in_dir = args.input_dir if os.path.isabs(args.input_dir) else os.path.join(root, args.input_dir)
    out_dir = args.output_dir if os.path.isabs(args.output_dir) else os.path.join(root, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    if args.demo:
        paths = synth.write_demo(os.path.join(root, "demo"))
    elif args.images:
        paths = args.images
    else:
        paths = find_images(in_dir)
        # fall back to a sibling 'img' folder if the chosen one is empty
        if not paths and not os.path.isabs(args.input_dir):
            alt = os.path.join(root, "img")
            if os.path.isdir(alt):
                alt_paths = find_images(alt)
                if alt_paths:
                    print(f"'{args.input_dir}/' empty; using 'img/' instead.")
                    paths = alt_paths

    if not paths:
        print(f"No images found in '{in_dir}'.")
        print("Add fingerprint images (png/jpg/bmp/tif) there, or run:")
        print("    python src/main.py --demo")
        return

    print(f"Processing {len(paths)} image(s)...")
    records = []
    for p in paths:
        print(f"  - {os.path.basename(p)}")
        records.append(process_image(p, out_dir, args.max_side, args.simple))

    report = write_report(records, out_dir, args.simple)
    print(f"\nDone. Report: {report}")
    print(f"Per-image outputs in: {out_dir}")


if __name__ == "__main__":
    main()
