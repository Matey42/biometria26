//! Generates the before/after figures used in the project report.
//!
//! It reuses the application's *real* image-processing module (the manually
//! implemented algorithms) through a `#[path]` include, so every figure is the
//! genuine output of the code shipped in `src/image`.
//!
//! Run from the project root with:
//!     cargo run --release --example generate_report_images

#[allow(dead_code, unused_imports)]
#[path = "../src/image/mod.rs"]
mod image; // application module (manual algorithms); reached as `crate::image`

use crate::image::{AVERAGING_3X3, GAUSSIAN_3X3, ImageData, SHARPEN_3X3, parse_kernel};

const OUT_DIR: &str = "docs/figures";
const PHOTO: &str = "docs/figures/source_photo.jpg";
const PHOTO_WIDTH: u32 = 480;

fn main() {
    // ---- Photograph (real test image) -----------------------------------
    let photo = load_photo(PHOTO, PHOTO_WIDTH);
    save(&photo, "photo_original.png");

    // Grayscale: two formulas, compared side by side in the report.
    let mut g_avg = photo.clone();
    g_avg.grayscale_average();
    save(&g_avg, "photo_gray_average.png");

    let mut g_lum = photo.clone();
    g_lum.grayscale_luminance();
    save(&g_lum, "photo_gray_luminance.png");

    // Brightness +/-.
    let mut bright_up = photo.clone();
    bright_up.adjust_brightness(60);
    save(&bright_up, "photo_brightness_plus.png");

    let mut bright_down = photo.clone();
    bright_down.adjust_brightness(-60);
    save(&bright_down, "photo_brightness_minus.png");

    // Contrast low / high.
    let mut contrast_low = photo.clone();
    contrast_low.adjust_contrast(0.5);
    save(&contrast_low, "photo_contrast_low.png");

    let mut contrast_high = photo.clone();
    contrast_high.adjust_contrast(1.8);
    save(&contrast_high, "photo_contrast_high.png");

    // Negative.
    let mut neg = photo.clone();
    neg.negative();
    save(&neg, "photo_negative.png");

    // Binarization at two thresholds.
    let mut bin_lo = photo.clone();
    bin_lo.binarize(90);
    save(&bin_lo, "photo_binar_t90.png");

    let mut bin_hi = photo.clone();
    bin_hi.binarize(150);
    save(&bin_hi, "photo_binar_t150.png");

    // Linear smoothing filters.
    save(
        &photo.convolve(&AVERAGING_3X3, 3, true).unwrap(),
        "photo_average.png",
    );
    save(
        &photo.convolve(&GAUSSIAN_3X3, 3, true).unwrap(),
        "photo_gaussian.png",
    );
    // Sharpening (sum of weights = 1, so it is applied without normalisation).
    save(
        &photo.convolve(&SHARPEN_3X3, 3, false).unwrap(),
        "photo_sharpen.png",
    );

    // Noise + non-linear vs linear denoising (median wins on impulse noise).
    let mut noisy = photo.clone();
    noisy.add_salt_and_pepper_noise(0.10, 7);
    save(&noisy, "photo_noise.png");
    save(
        &noisy.median_filter(3).unwrap(),
        "photo_median_on_noise.png",
    );
    save(
        &noisy.convolve(&AVERAGING_3X3, 3, true).unwrap(),
        "photo_average_on_noise.png",
    );

    // User-defined kernel: a 5x5 averaging mask entered as text in the UI.
    let (kernel, size) =
        parse_kernel("1 1 1 1 1\n1 1 1 1 1\n1 1 1 1 1\n1 1 1 1 1\n1 1 1 1 1").unwrap();
    save(
        &photo.convolve(&kernel, size, true).unwrap(),
        "photo_custom_box5.png",
    );

    // Laplacian-based sharpening (adds the second derivative back to the image).
    save(
        &photo.laplacian_sharpen(false, 0.6),
        "photo_laplacian_sharpen.png",
    );

    // Edge detectors on the photograph.
    save(&photo.roberts_edge(), "photo_edge_roberts.png");
    save(&photo.sobel_edge(), "photo_edge_sobel.png");
    save(&photo.prewitt_edge(), "photo_edge_prewitt.png");
    save(&photo.laplacian_edge(false), "photo_edge_lap4.png");
    save(&photo.laplacian_edge(true), "photo_edge_lap8.png");

    println!("done");
}

/// Loads the photograph and scales it down to a consistent width so that every
/// figure in the report has the same resolution and on-page size.
fn load_photo(path: &str, target_w: u32) -> ImageData {
    let dynamic = ::image::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let scaled = dynamic.resize(
        target_w,
        target_w * 100,
        ::image::imageops::FilterType::Lanczos3,
    );
    ImageData::from_dynamic(scaled).expect("convert photo to ImageData")
}

fn save(img: &ImageData, name: &str) {
    let path = format!("{OUT_DIR}/{name}");
    img.to_rgb_image()
        .expect("rgb buffer")
        .save(&path)
        .unwrap_or_else(|e| panic!("save {path}: {e}"));
    println!("wrote {path}");
}
