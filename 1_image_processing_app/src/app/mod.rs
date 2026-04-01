mod panels;
mod performance;

use std::{
    path::PathBuf,
    sync::mpsc::{self, Receiver, Sender},
    time::{Duration, Instant},
};

use eframe::egui::{self, ColorImage, TextureHandle, TextureOptions, Vec2};
use egui_plot::PlotPoint;
use rfd::FileDialog;

use crate::image::{
    AVERAGING_3X3, AnalysisData, GAUSSIAN_3X3, ImageData, ProcessingError, SHARPEN_3X3,
    parse_kernel,
};

use self::performance::PerformanceStats;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GrayscaleMethod {
    Average,
    Luminance,
}

impl GrayscaleMethod {
    fn label(self) -> &'static str {
        match self {
            Self::Average => "Average",
            Self::Luminance => "Luminance",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FilterPreset {
    Averaging,
    Gaussian,
    Sharpening,
}

impl FilterPreset {
    fn label(self) -> &'static str {
        match self {
            Self::Averaging => "Averaging 3x3",
            Self::Gaussian => "Gaussian 3x3",
            Self::Sharpening => "Sharpening 3x3",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MedianWindow {
    Three,
    Five,
}

impl MedianWindow {
    fn label(self) -> &'static str {
        match self {
            Self::Three => "3x3 window",
            Self::Five => "5x5 window",
        }
    }

    fn size(self) -> usize {
        match self {
            Self::Three => 3,
            Self::Five => 5,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LaplacianVariant {
    FourNeighbor,
    EightNeighbor,
}

impl LaplacianVariant {
    fn label(self) -> &'static str {
        match self {
            Self::FourNeighbor => "4-neighbor",
            Self::EightNeighbor => "8-neighbor",
        }
    }

    fn uses_diagonals(self) -> bool {
        matches!(self, Self::EightNeighbor)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeMethod {
    Roberts,
    Sobel,
    Prewitt,
    LaplacianFour,
    LaplacianEight,
}

impl EdgeMethod {
    fn label(self) -> &'static str {
        match self {
            Self::Roberts => "Roberts Cross",
            Self::Sobel => "Sobel",
            Self::Prewitt => "Prewitt",
            Self::LaplacianFour => "Laplacian (4-neighbor)",
            Self::LaplacianEight => "Laplacian (8-neighbor)",
        }
    }
}

#[derive(Clone)]
struct PreviewSettings {
    grayscale_enabled: bool,
    grayscale_method: GrayscaleMethod,
    brightness_enabled: bool,
    brightness: i32,
    contrast_enabled: bool,
    contrast: f32,
    noise_enabled: bool,
    noise_density: u8,
    noise_seed: u32,
    threshold_enabled: bool,
    threshold: u8,
    negative_enabled: bool,
    filter_enabled: bool,
    filter_preset: FilterPreset,
    median_enabled: bool,
    median_window: MedianWindow,
    laplacian_sharpen_enabled: bool,
    laplacian_variant: LaplacianVariant,
    laplacian_strength: f32,
    edge_enabled: bool,
    edge_method: EdgeMethod,
    custom_kernel_enabled: bool,
    custom_kernel: String,
    normalize_custom_kernel: bool,
}

impl Default for PreviewSettings {
    fn default() -> Self {
        Self {
            grayscale_enabled: false,
            grayscale_method: GrayscaleMethod::Luminance,
            brightness_enabled: false,
            brightness: 0,
            contrast_enabled: false,
            contrast: 1.0,
            noise_enabled: false,
            noise_density: 8,
            noise_seed: 7,
            threshold_enabled: false,
            threshold: 128,
            negative_enabled: false,
            filter_enabled: false,
            filter_preset: FilterPreset::Gaussian,
            median_enabled: false,
            median_window: MedianWindow::Three,
            laplacian_sharpen_enabled: false,
            laplacian_variant: LaplacianVariant::FourNeighbor,
            laplacian_strength: 0.5,
            edge_enabled: false,
            edge_method: EdgeMethod::Sobel,
            custom_kernel_enabled: false,
            custom_kernel: "0 -1 0\n-1 5 -1\n0 -1 0".to_string(),
            normalize_custom_kernel: false,
        }
    }
}

impl PreviewSettings {
    #[cfg(test)]
    fn build_preview(&self, original: &ImageData) -> Result<ImageData, ProcessingError> {
        self.build_preview_owned(original.clone())
    }

    fn build_preview_owned(&self, mut image: ImageData) -> Result<ImageData, ProcessingError> {
        if self.grayscale_enabled {
            match self.grayscale_method {
                GrayscaleMethod::Average => image.grayscale_average(),
                GrayscaleMethod::Luminance => image.grayscale_luminance(),
            }
        }

        if self.brightness_enabled {
            image.adjust_brightness(self.brightness);
        }

        if self.contrast_enabled {
            image.adjust_contrast(self.contrast);
        }

        if self.negative_enabled {
            image.negative();
        }

        if self.noise_enabled {
            image.add_salt_and_pepper_noise(
                self.noise_density as f32 / 100.0,
                self.noise_seed as u64,
            );
        }

        if self.threshold_enabled {
            image.binarize(self.threshold);
        }

        if self.filter_enabled {
            image = match self.filter_preset {
                FilterPreset::Averaging => image.convolve(&AVERAGING_3X3, 3, true)?,
                FilterPreset::Gaussian => image.convolve(&GAUSSIAN_3X3, 3, true)?,
                FilterPreset::Sharpening => image.convolve(&SHARPEN_3X3, 3, false)?,
            };
        }

        if self.median_enabled {
            image = image.median_filter(self.median_window.size())?;
        }

        if self.custom_kernel_enabled {
            let (kernel, size) = parse_kernel(&self.custom_kernel)?;
            image = image.convolve(&kernel, size, self.normalize_custom_kernel)?;
        }

        if self.laplacian_sharpen_enabled {
            image = image.laplacian_sharpen(
                self.laplacian_variant.uses_diagonals(),
                self.laplacian_strength,
            );
        }

        if self.edge_enabled {
            image = match self.edge_method {
                EdgeMethod::Roberts => image.roberts_edge(),
                EdgeMethod::Sobel => image.sobel_edge(),
                EdgeMethod::Prewitt => image.prewitt_edge(),
                EdgeMethod::LaplacianFour => image.laplacian_edge(false),
                EdgeMethod::LaplacianEight => image.laplacian_edge(true),
            };
        }

        Ok(image)
    }

    fn active_effects(&self) -> usize {
        [
            self.grayscale_enabled,
            self.brightness_enabled,
            self.contrast_enabled,
            self.noise_enabled,
            self.threshold_enabled,
            self.negative_enabled,
            self.filter_enabled,
            self.median_enabled,
            self.custom_kernel_enabled,
            self.laplacian_sharpen_enabled,
            self.edge_enabled,
        ]
        .into_iter()
        .filter(|enabled| *enabled)
        .count()
    }
}

struct PreviewJob {
    revision: u64,
    reason: String,
    original: ImageData,
    settings: PreviewSettings,
    include_analysis: bool,
}

struct PreviewOutput {
    revision: u64,
    reason: String,
    elapsed: Duration,
    result: Result<(ImageData, Option<AnalysisData>), ProcessingError>,
}

struct PreviewWorker {
    job_tx: Sender<PreviewJob>,
    result_rx: Receiver<PreviewOutput>,
}

impl PreviewWorker {
    fn new() -> Self {
        let (job_tx, job_rx) = mpsc::channel::<PreviewJob>();
        let (result_tx, result_rx) = mpsc::channel::<PreviewOutput>();

        std::thread::Builder::new()
            .name("preview-worker".to_string())
            .spawn(move || {
                while let Ok(mut job) = job_rx.recv() {
                    while let Ok(newer_job) = job_rx.try_recv() {
                        job = newer_job;
                    }

                    let started_at = Instant::now();
                    let result = job.settings.build_preview_owned(job.original).map(|image| {
                        let analysis = job.include_analysis.then(|| image.analysis());
                        (image, analysis)
                    });

                    if result_tx
                        .send(PreviewOutput {
                            revision: job.revision,
                            reason: job.reason,
                            elapsed: started_at.elapsed(),
                            result,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .expect("failed to start preview worker");

        Self { job_tx, result_rx }
    }
}

struct AnalysisCache {
    histogram: [u32; 256],
    horizontal_points: Vec<PlotPoint>,
    vertical_points: Vec<PlotPoint>,
}

impl From<AnalysisData> for AnalysisCache {
    fn from(analysis: AnalysisData) -> Self {
        let AnalysisData {
            histogram,
            horizontal_projection,
            vertical_projection,
        } = analysis;

        let horizontal_points = horizontal_projection
            .into_iter()
            .enumerate()
            .map(|(idx, value)| PlotPoint::new(idx as f64, value as f64))
            .collect();

        let vertical_points = vertical_projection
            .into_iter()
            .enumerate()
            .map(|(idx, value)| PlotPoint::new(idx as f64, value as f64))
            .collect();

        Self {
            histogram,
            horizontal_points,
            vertical_points,
        }
    }
}

pub struct ImageProcessingApp {
    original: Option<ImageData>,
    processed: Option<ImageData>,
    original_texture: Option<TextureHandle>,
    processed_texture: Option<TextureHandle>,
    analysis: Option<AnalysisCache>,
    show_analysis_panels: bool,
    status: String,
    last_loaded: Option<PathBuf>,
    preview_settings: PreviewSettings,
    preview_worker: PreviewWorker,
    preview_revision: u64,
    preview_pending: bool,
    preview_zoom: f32,
    preview_scroll: Vec2,
    performance: PerformanceStats,
}

impl Default for ImageProcessingApp {
    fn default() -> Self {
        Self {
            original: None,
            processed: None,
            original_texture: None,
            processed_texture: None,
            analysis: None,
            show_analysis_panels: false,
            status: "Load an image to begin".to_string(),
            last_loaded: None,
            preview_settings: PreviewSettings::default(),
            preview_worker: PreviewWorker::new(),
            preview_revision: 0,
            preview_pending: false,
            preview_zoom: 1.0,
            preview_scroll: Vec2::ZERO,
            performance: PerformanceStats::default(),
        }
    }
}

impl ImageProcessingApp {
    fn load_image(&mut self, ctx: &egui::Context) {
        if let Some(path) = FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "bmp", "tiff"])
            .pick_file()
        {
            match image::open(&path)
                .map_err(|err| format!("Failed to open image: {err}"))
                .and_then(|img| ImageData::from_dynamic(img).map_err(|err| err.to_string()))
            {
                Ok(image) => {
                    self.last_loaded = Some(path);
                    self.replace_images(ctx, image, "Loaded image");
                }
                Err(err) => self.status = err,
            }
        }
    }

    fn save_image(&mut self) {
        let Some(current) = &self.processed else {
            self.status = "No processed image to save".to_string();
            return;
        };

        let default_name = self
            .last_loaded
            .as_ref()
            .and_then(|path| path.file_stem())
            .and_then(|name| name.to_str())
            .map(|name| format!("{name}_processed.png"))
            .unwrap_or_else(|| "processed.png".to_string());

        if let Some(path) = FileDialog::new()
            .add_filter("PNG", &["png"])
            .set_file_name(&default_name)
            .save_file()
        {
            match current
                .to_rgb_image()
                .map_err(|err| err.to_string())
                .and_then(|img| img.save(&path).map_err(|err| err.to_string()))
            {
                Ok(()) => self.status = format!("Saved {}", path.display()),
                Err(err) => self.status = format!("Failed to save image: {err}"),
            }
        }
    }

    fn reset(&mut self, ctx: &egui::Context) {
        self.preview_settings = PreviewSettings::default();

        if self.original.is_some() {
            self.render_preview(ctx, "Reset to original");
        } else {
            self.status = "Load an image first".to_string();
        }
    }

    fn replace_images(&mut self, ctx: &egui::Context, image: ImageData, reason: &str) {
        self.original = Some(image);
        self.reset_view();
        self.sync_original_texture(ctx);
        self.queue_preview(reason);
    }

    fn set_processed_image(
        &mut self,
        ctx: &egui::Context,
        image: ImageData,
        analysis: Option<AnalysisData>,
    ) {
        self.processed = Some(image);
        self.sync_processed_texture(ctx);
        self.analysis = analysis.map(AnalysisCache::from);
    }

    fn sync_original_texture(&mut self, ctx: &egui::Context) {
        if let Some(image) = &self.original {
            Self::upsert_texture(ctx, &mut self.original_texture, "original_texture", image);
        } else {
            self.original_texture = None;
        }
    }

    fn sync_processed_texture(&mut self, ctx: &egui::Context) {
        if let Some(image) = &self.processed {
            Self::upsert_texture(ctx, &mut self.processed_texture, "processed_texture", image);
        } else {
            self.processed_texture = None;
        }
    }

    fn upsert_texture(
        ctx: &egui::Context,
        slot: &mut Option<TextureHandle>,
        name: &str,
        image: &ImageData,
    ) {
        let color_image = ColorImage::from_rgb([image.width, image.height], &image.data);

        if let Some(texture) = slot.as_mut() {
            texture.set(color_image, TextureOptions::LINEAR);
        } else {
            *slot = Some(ctx.load_texture(name, color_image, TextureOptions::LINEAR));
        }
    }

    fn reset_view(&mut self) {
        self.preview_zoom = 1.0;
        self.preview_scroll = Vec2::ZERO;
    }

    fn render_preview(&mut self, ctx: &egui::Context, reason: &str) {
        self.queue_preview(reason);
        self.collect_preview_results(ctx);
    }

    fn queue_preview(&mut self, reason: &str) {
        let Some(original) = self.original.as_ref() else {
            self.status = "Load an image first".to_string();
            return;
        };

        self.preview_revision = self.preview_revision.wrapping_add(1);
        self.preview_pending = true;

        let job = PreviewJob {
            revision: self.preview_revision,
            reason: reason.to_string(),
            original: original.clone(),
            settings: self.preview_settings.clone(),
            include_analysis: self.show_analysis_panels,
        };

        let active_effects = self.preview_settings.active_effects();
        self.status = if active_effects == 0 {
            format!("{reason}. Rendering original image...")
        } else {
            format!("{reason}. Rendering {active_effects} effect(s)...")
        };

        if self.preview_worker.job_tx.send(job).is_err() {
            self.preview_pending = false;
            self.status = "Preview worker stopped unexpectedly".to_string();
        }
    }

    fn collect_preview_results(&mut self, ctx: &egui::Context) {
        let mut latest_result = None;

        while let Ok(result) = self.preview_worker.result_rx.try_recv() {
            latest_result = Some(result);
        }

        let Some(result) = latest_result else {
            return;
        };

        if result.revision != self.preview_revision {
            return;
        }

        self.preview_pending = false;

        match result.result {
            Ok((image, analysis)) => {
                let active_effects = self.preview_settings.active_effects();
                self.set_processed_image(ctx, image, analysis);
                self.performance.record_operation(result.elapsed);
                self.status = if active_effects == 0 {
                    format!("{}. Showing original image", result.reason)
                } else {
                    format!(
                        "{}. Applied {active_effects} effect(s) in {:.2} ms",
                        result.reason,
                        result.elapsed.as_secs_f32() * 1_000.0
                    )
                };
            }
            Err(err) => {
                self.status = format!("{} failed: {err}", result.reason);
            }
        }
    }

    fn rebuild_analysis_cache(&mut self) {
        let Some(processed) = self.processed.as_ref() else {
            self.analysis = None;
            return;
        };

        self.analysis = Some(AnalysisCache::from(processed.analysis()));
    }
}

impl eframe::App for ImageProcessingApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.collect_preview_results(ctx);

        if self.preview_pending {
            ctx.request_repaint_after(Duration::from_millis(16));
        }
        self.performance.update(ctx, frame);

        egui::TopBottomPanel::top("top_panel").show(ctx, |ui| {
            self.draw_status_bar(ui);
        });

        egui::SidePanel::left("controls_panel")
            .resizable(true)
            .default_width(280.0)
            .show(ctx, |ui| {
                self.draw_controls(ui, ctx);
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading(if self.show_analysis_panels {
                "Image preview and analysis"
            } else {
                "Image preview"
            });
            self.draw_preview_layout(ui);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{GrayscaleMethod, PreviewSettings};
    use crate::image::ImageData;

    fn sample_image() -> ImageData {
        ImageData {
            width: 1,
            height: 1,
            data: vec![20, 40, 60],
        }
    }

    #[test]
    fn disabled_effects_return_the_original_image() {
        let settings = PreviewSettings::default();
        let original = sample_image();

        let preview = settings.build_preview(&original).unwrap();

        assert_eq!(preview.data, original.data);
    }

    #[test]
    fn preview_is_rebuilt_from_original_when_only_one_effect_is_enabled() {
        let mut settings = PreviewSettings {
            grayscale_enabled: true,
            grayscale_method: GrayscaleMethod::Average,
            ..PreviewSettings::default()
        };
        let original = sample_image();

        let grayscale = settings.build_preview(&original).unwrap();
        assert_eq!(grayscale.data, vec![40, 40, 40]);

        settings.grayscale_enabled = false;
        settings.brightness_enabled = true;
        settings.brightness = 10;

        let brightened = settings.build_preview(&original).unwrap();
        assert_eq!(brightened.data, vec![30, 50, 70]);
    }
}
