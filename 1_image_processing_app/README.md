# Image Processing Application — Biometria, Projekt 1

A desktop image-processing application written in **Rust** (`eframe`/`egui`).
Every image-transformation algorithm (grayscale, tone operations, convolution
filtering, median filtering, edge detection, histogram, projections) is
implemented **manually on raw pixels** — no ready-made image-processing library
is used. External crates handle only the GUI and file reading/writing.

The full report (PDF, in Polish) is in [`docs/sprawozdanie.pdf`](docs/sprawozdanie.pdf).

---

## Requirements

- **Rust toolchain**, edition 2024 (Rust **1.85+**). Install via <https://rustup.rs>.
- A desktop environment — the app opens a native window.

Dependencies (fetched automatically by Cargo): `eframe`/`egui` (GUI),
`egui_plot` (histogram/projection plots), `image` (file I/O only),
`rfd` (file dialogs), `thiserror` (error types).

---

## Build & run

```sh
cargo run --release      # build and start the application
cargo check              # fast compile check
cargo test               # run the unit-test suite
```

The application **takes no command-line arguments** — everything is controlled
from the GUI. After it starts, click **Load image** and pick a `.png`, `.jpg`,
`.jpeg`, `.bmp` or `.tiff` file.

### Top buttons

| Button | Action |
|---|---|
| Load image | Open an image file (file dialog). |
| Save processed image | Save the current result as PNG. |
| Reset effects | Disable all operations, show the original. |
| Reset view | Reset zoom and pan. |
| Show histogram and projections | Toggle the analysis panels. |

---

## Parameters (in-app controls)

Operations are applied in a fixed **pipeline order** and can be toggled/configured
independently; the preview updates live:

```
grayscale → brightness → contrast → negative → noise → binarization
          → preset filter → median → custom kernel → Laplacian sharpening → edges
```

| Operation | Parameter | Range / options | Default |
|---|---|---|---|
| Grayscale | method | `Average`, `Luminance` | Luminance |
| Brightness | offset Δ | `-255 … 255` | 0 |
| Contrast | factor *k* | `0.1 … 3.0` | 1.0 |
| Negative | — | on / off | off |
| Binarization | threshold *T* | `0 … 255` | 128 |
| Preset filter | mask | `Averaging 3×3`, `Gaussian 3×3`, `Sharpening 3×3` | Gaussian |
| Median filter | window | `3×3`, `5×5` | 3×3 |
| Custom kernel | matrix (text) + `Normalize by kernel sum` | square, odd size (3×3, 5×5, …) | sharpen 3×3 |
| Laplacian sharpening | variant + strength *c* | `4-neighbor` / `8-neighbor`, `0.1 … 2.0` | 4-neighbor, 0.5 |
| Edge detection | operator | `Roberts`, `Sobel`, `Prewitt`, `Laplacian 4`, `Laplacian 8` | Sobel |
| Salt-and-pepper noise | density, seed | `1 … 50 %`, integer seed | 8 %, 7 |
| Zoom | multiplier | `0.25 … 8×` (preset 0.5/1/2×) | 1× |

The **custom kernel** is entered as text — one matrix row per line, values
separated by spaces, commas or semicolons, e.g.:

```
0 -1 0
-1 5 -1
0 -1 0
```

---

## Implemented functions (abbreviated reference)

All processing lives under `src/image/`. Functions operate on `ImageData`
(width, height, contiguous RGB byte buffer); results are clamped to `0..=255`.

**Tone / point operations — `src/image/ops/tone.rs`**

| Function | Description |
|---|---|
| `grayscale_average` | Grayscale by `(R + G + B) / 3`. |
| `grayscale_luminance` | Perceptual grayscale `0.299·R + 0.587·G + 0.114·B`. |
| `adjust_brightness(value)` | Add a constant to every channel, clamp. |
| `adjust_contrast(factor)` | Scale around 128: `(L−128)·k + 128`, clamp. |
| `negative` | Invert every channel: `255 − L`. |
| `binarize(threshold)` | Black/white split by grayscale threshold. |

**Convolution & non-linear filters — `src/image/ops/filters.rs`**

| Function | Description |
|---|---|
| `convolve(kernel, size, normalize)` | Generic *N×N* convolution; edge pixels are replicated (clamped coords); optional normalization by the sum of weights. |
| `median_filter(size)` | Non-linear median over an *N×N* window — removes impulse noise, preserves edges. |

**Predefined masks & parser — `src/image/kernels.rs`**

| Item | Description |
|---|---|
| `AVERAGING_3X3`, `GAUSSIAN_3X3`, `SHARPEN_3X3` | Built-in 3×3 masks. |
| `parse_kernel(text)` | Parse and validate a user matrix (square, odd size). |

**Edge detection & sharpening — `src/image/ops/edge.rs`**

| Function | Description |
|---|---|
| `roberts_edge` | Roberts cross, 2×2 diagonal differences, `|Gx|+|Gy|`. |
| `sobel_edge` | Sobel 3×3 gradient, magnitude `√(Gx²+Gy²)`. |
| `prewitt_edge` | Prewitt 3×3 gradient (equal weights). |
| `laplacian_edge(diagonal)` | Laplacian edges, 4- or 8-neighbor mask. |
| `laplacian_sharpen(diagonal, strength)` | Sharpening: `f + c·∇²f`, per channel (keeps colour). |

**Noise & analysis**

| Function | Description |
|---|---|
| `add_salt_and_pepper_noise(density, seed)` — `ops/noise.rs` | Deterministic impulse noise (XorShift64 PRNG) for testing. |
| `AnalysisData::from_image` — `analysis.rs` | Histogram (256 bins) + horizontal/vertical projections, computed in one pass. |

---

## Regenerating the report figures (optional)

The before/after figures in the report are produced by the **real** algorithm
code through an example binary:

```sh
cargo run --release --example generate_report_images
```

It reads `docs/figures/source_photo.jpg` and writes the result PNGs into
`docs/figures/`.

---

## Project structure

```
src/
  main.rs                 # window setup / app entry point
  app/                    # egui UI, preview pipeline, worker thread
  image/
    data.rs               # ImageData (RGB buffer) + file conversion
    ops/                  # tone, filters, edge, noise (the algorithms)
    kernels.rs            # preset masks + custom-kernel parser
    analysis.rs           # histogram and projections
docs/                     # LaTeX report + figures (sprawozdanie.pdf)
examples/                 # figure generator
```

---

## Notes

- All image transformations are written from scratch; the `image` crate is used
  **only** to decode/encode files into an RGB buffer.
- Pixel values are always clamped to `0..=255`; image borders in neighborhood
  operations are handled by replicating the edge pixel.
