# Iris Recognition — BIO 2026 Project 2

## Short theory

This project recognizes a person using iris images. The program detects the pupil and iris boundaries, unwraps the iris with Daugman's rubber-sheet model, creates an iris code with Gabor filters, and compares two iris codes using normalized Hamming distance.

Lower Hamming distance means the irises are more similar. The result is classified as `SAME EYE` or `DIFFERENT` using a decision threshold.

## How to start

Requires **Python 3.10+**.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the GUI:

```bash
python gui.py
```

Segment one image:

```bash
python iris_recognition.py segment path/to/eye.bmp --xp 3.0 --xi 1.4 --out out
```

Compare two images:

```bash
python iris_recognition.py compare a.bmp b.bmp --xp 3.0 --xi 1.4 --f 0.09
```

Evaluate dataset:

```bash
python evaluate.py path/to/MMU --xp 3.0 --xi 1.4 --f 0.09 --threshold 0.385 --min-quality 0.85
```

## Dataset layout

Expected MMU dataset structure:

```text
MMU/
├── 001/
│   ├── left/
│   │   ├── aeval1.bmp
│   │   └── aeval2.bmp
│   └── right/
│       └── aeval1.bmp
├── 002/
│   └── ...
└── ...
```

## Recommended parameters

| Parameter | Recommended value | Meaning |
|---|---:|---|
| `--xp` | `3.0` | Pupil detection threshold divisor |
| `--xi` | `1.4` | Iris boundary threshold divisor |
| `--f` | `0.09` | Gabor filter frequency (σ_θ auto-set to λ/4 = 1/(4·f); tuned on MMU) |
| `--threshold` | `0.385` | Matching decision threshold (≈ EER point; use ~0.36 for a low-FAR operating point) |

## Useful flags

| Flag | Description |
|---|---|
| `--out out` | Saves segmentation output files |
| `--max-subjects N` | Evaluates only the first `N` groups (eyes) |
| `--min-quality Q` | Rejects images whose segmentation quality (0–1) is below `Q` (failure-to-acquire). `0.85` drops ~6.7% of MMU and lowers EER to ≈ 6.4% |
| `--out results.csv` | Saves evaluation results to CSV |
| `--bands N` | Sets the number of radial iris-code bands |
| `--samples M` | Sets the number of angular samples per band |
| `--group-depth N` | Sets how many folder levels identify one iris |

## Notes

For the standard MMU layout:

```text
MMU/<subject>/<eye>/*.bmp
```

use:

```bash
--group-depth 2
```

For datasets where each iris has its own folder:

```text
DB/<iris_id>/*.bmp
```

use:

```bash
--group-depth 1
```
