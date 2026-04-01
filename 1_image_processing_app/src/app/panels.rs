use eframe::egui::{self, ScrollArea, TextureHandle, Vec2};
use egui_plot::{Bar, BarChart, Line, Plot};

use super::{
    EdgeMethod, FilterPreset, GrayscaleMethod, ImageProcessingApp, LaplacianVariant, MedianWindow,
};

impl ImageProcessingApp {
    pub(super) fn draw_status_bar(&self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.strong(&self.status);
            ui.separator();
            ui.label(format!("FPS: {:.1}", self.performance.fps()));
            ui.separator();
            ui.label(format!("Frame: {:.2} ms", self.performance.frame_ms()));

            if let Some(cpu_ms) = self.performance.cpu_ms() {
                ui.separator();
                ui.label(format!("CPU: {:.2} ms", cpu_ms));
            }

            if let Some(last_operation_ms) = self.performance.last_operation_ms() {
                ui.separator();
                ui.label(format!("Last op: {:.2} ms", last_operation_ms));
            }

            if self.preview_pending {
                ui.separator();
                ui.label("Preview: rendering");
            }
        });
    }

    pub(super) fn draw_controls(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Controls");
        ui.separator();

        if ui.button("Load image").clicked() {
            self.load_image(ctx);
        }
        if ui.button("Save processed image").clicked() {
            self.save_image();
        }
        if ui.button("Reset effects").clicked() {
            self.reset(ctx);
        }
        if ui.button("Reset view").clicked() {
            self.reset_view();
            ctx.request_repaint();
        }

        if let Some(image) = &self.original {
            ui.separator();
            ui.label(format!("Image size: {} x {}", image.width, image.height));
        }

        ui.separator();
        let analysis_toggled = ui
            .checkbox(
                &mut self.show_analysis_panels,
                "Show histogram and projections",
            )
            .changed();

        if analysis_toggled && self.show_analysis_panels && self.analysis.is_none() {
            self.rebuild_analysis_cache();
        }

        let mut preview_dirty = false;
        let mut view_dirty = false;

        ui.separator();
        ui.label("Realtime preview");
        ui.small(
            "Pipeline: tone -> noise -> threshold -> filters -> custom kernel -> Laplacian sharpening -> edges.",
        );

        egui::CollapsingHeader::new("Tone and threshold")
            .default_open(true)
            .show(ui, |ui| {
                preview_dirty |= ui
                    .checkbox(
                        &mut self.preview_settings.grayscale_enabled,
                        "Enable grayscale conversion",
                    )
                    .changed();
                ui.add_enabled_ui(self.preview_settings.grayscale_enabled, |ui| {
                    ui.horizontal(|ui| {
                        preview_dirty |= ui
                            .selectable_value(
                                &mut self.preview_settings.grayscale_method,
                                GrayscaleMethod::Average,
                                GrayscaleMethod::Average.label(),
                            )
                            .changed();
                        preview_dirty |= ui
                            .selectable_value(
                                &mut self.preview_settings.grayscale_method,
                                GrayscaleMethod::Luminance,
                                GrayscaleMethod::Luminance.label(),
                            )
                            .changed();
                    });
                });

                ui.horizontal(|ui| {
                    preview_dirty |= ui
                        .checkbox(&mut self.preview_settings.brightness_enabled, "Brightness")
                        .changed();
                    preview_dirty |= ui
                        .add_enabled(
                            self.preview_settings.brightness_enabled,
                            egui::Slider::new(&mut self.preview_settings.brightness, -255..=255)
                                .show_value(true),
                        )
                        .changed();
                });

                ui.horizontal(|ui| {
                    preview_dirty |= ui
                        .checkbox(&mut self.preview_settings.contrast_enabled, "Contrast")
                        .changed();
                    preview_dirty |= ui
                        .add_enabled(
                            self.preview_settings.contrast_enabled,
                            egui::Slider::new(&mut self.preview_settings.contrast, 0.1..=3.0)
                                .show_value(true),
                        )
                        .changed();
                });

                preview_dirty |= ui
                    .checkbox(&mut self.preview_settings.negative_enabled, "Negative")
                    .changed();

                ui.horizontal(|ui| {
                    preview_dirty |= ui
                        .checkbox(
                            &mut self.preview_settings.threshold_enabled,
                            "Binarization threshold",
                        )
                        .changed();
                    preview_dirty |= ui
                        .add_enabled(
                            self.preview_settings.threshold_enabled,
                            egui::Slider::new(&mut self.preview_settings.threshold, 0..=255)
                                .show_value(true),
                        )
                        .changed();
                });
            });

        egui::CollapsingHeader::new("Filters and kernels")
            .default_open(true)
            .show(ui, |ui| {
                preview_dirty |= ui
                    .checkbox(
                        &mut self.preview_settings.filter_enabled,
                        "Enable preset convolution filter",
                    )
                    .changed();
                ui.add_enabled_ui(self.preview_settings.filter_enabled, |ui| {
                    egui::ComboBox::from_label("Preset filter")
                        .selected_text(self.preview_settings.filter_preset.label())
                        .show_ui(ui, |ui| {
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.filter_preset,
                                    FilterPreset::Averaging,
                                    FilterPreset::Averaging.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.filter_preset,
                                    FilterPreset::Gaussian,
                                    FilterPreset::Gaussian.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.filter_preset,
                                    FilterPreset::Sharpening,
                                    FilterPreset::Sharpening.label(),
                                )
                                .changed();
                        });
                });

                preview_dirty |= ui
                    .checkbox(
                        &mut self.preview_settings.median_enabled,
                        "Enable median filter",
                    )
                    .changed();
                ui.add_enabled_ui(self.preview_settings.median_enabled, |ui| {
                    egui::ComboBox::from_label("Median neighborhood")
                        .selected_text(self.preview_settings.median_window.label())
                        .show_ui(ui, |ui| {
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.median_window,
                                    MedianWindow::Three,
                                    MedianWindow::Three.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.median_window,
                                    MedianWindow::Five,
                                    MedianWindow::Five.label(),
                                )
                                .changed();
                        });
                });

                preview_dirty |= ui
                    .checkbox(
                        &mut self.preview_settings.custom_kernel_enabled,
                        "Enable custom kernel",
                    )
                    .changed();
                ui.add_enabled_ui(self.preview_settings.custom_kernel_enabled, |ui| {
                    preview_dirty |= ui
                        .checkbox(
                            &mut self.preview_settings.normalize_custom_kernel,
                            "Normalize by kernel sum",
                        )
                        .changed();
                    preview_dirty |= ui
                        .add(
                            egui::TextEdit::multiline(&mut self.preview_settings.custom_kernel)
                                .hint_text("Example:\n0 -1 0\n-1 5 -1\n0 -1 0")
                                .desired_rows(4),
                        )
                        .changed();
                    ui.small("Custom kernel runs after the preset and median filters.");
                });
            });

        egui::CollapsingHeader::new("Edges and sharpening")
            .default_open(true)
            .show(ui, |ui| {
                preview_dirty |= ui
                    .checkbox(
                        &mut self.preview_settings.laplacian_sharpen_enabled,
                        "Enable Laplacian sharpening",
                    )
                    .changed();
                ui.add_enabled_ui(self.preview_settings.laplacian_sharpen_enabled, |ui| {
                    egui::ComboBox::from_label("Laplacian variant")
                        .selected_text(self.preview_settings.laplacian_variant.label())
                        .show_ui(ui, |ui| {
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.laplacian_variant,
                                    LaplacianVariant::FourNeighbor,
                                    LaplacianVariant::FourNeighbor.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.laplacian_variant,
                                    LaplacianVariant::EightNeighbor,
                                    LaplacianVariant::EightNeighbor.label(),
                                )
                                .changed();
                        });
                    preview_dirty |= ui
                        .add(
                            egui::Slider::new(
                                &mut self.preview_settings.laplacian_strength,
                                0.1..=2.0,
                            )
                            .text("Strength"),
                        )
                        .changed();
                });

                preview_dirty |= ui
                    .checkbox(
                        &mut self.preview_settings.edge_enabled,
                        "Enable edge detection",
                    )
                    .changed();
                ui.add_enabled_ui(self.preview_settings.edge_enabled, |ui| {
                    egui::ComboBox::from_label("Edge detector")
                        .selected_text(self.preview_settings.edge_method.label())
                        .show_ui(ui, |ui| {
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.edge_method,
                                    EdgeMethod::Roberts,
                                    EdgeMethod::Roberts.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.edge_method,
                                    EdgeMethod::Sobel,
                                    EdgeMethod::Sobel.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.edge_method,
                                    EdgeMethod::Prewitt,
                                    EdgeMethod::Prewitt.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.edge_method,
                                    EdgeMethod::LaplacianFour,
                                    EdgeMethod::LaplacianFour.label(),
                                )
                                .changed();
                            preview_dirty |= ui
                                .selectable_value(
                                    &mut self.preview_settings.edge_method,
                                    EdgeMethod::LaplacianEight,
                                    EdgeMethod::LaplacianEight.label(),
                                )
                                .changed();
                        });
                });
            });

        egui::CollapsingHeader::new("Noise and view")
            .default_open(true)
            .show(ui, |ui| {
                preview_dirty |= ui
                    .checkbox(
                        &mut self.preview_settings.noise_enabled,
                        "Add salt-and-pepper noise",
                    )
                    .changed();
                ui.add_enabled_ui(self.preview_settings.noise_enabled, |ui| {
                    preview_dirty |= ui
                        .add(
                            egui::Slider::new(&mut self.preview_settings.noise_density, 1..=50)
                                .text("Density (%)"),
                        )
                        .changed();
                    preview_dirty |= ui
                        .add(
                            egui::DragValue::new(&mut self.preview_settings.noise_seed)
                                .range(1..=999_999)
                                .prefix("Seed ")
                                .speed(1.0),
                        )
                        .changed();
                    ui.small("Useful for testing the median filter and edge stability.");
                });

                ui.separator();
                ui.label("Preview zoom");
                ui.horizontal(|ui| {
                    if ui.small_button("0.5x").clicked() {
                        self.preview_zoom = 0.5;
                        self.preview_scroll = Vec2::ZERO;
                        view_dirty = true;
                    }
                    if ui.small_button("1x").clicked() {
                        self.preview_zoom = 1.0;
                        self.preview_scroll = Vec2::ZERO;
                        view_dirty = true;
                    }
                    if ui.small_button("2x").clicked() {
                        self.preview_zoom = 2.0;
                        self.preview_scroll = Vec2::ZERO;
                        view_dirty = true;
                    }
                });
                view_dirty |= ui
                    .add(
                        egui::Slider::new(&mut self.preview_zoom, 0.25..=8.0)
                            .logarithmic(true)
                            .text("Zoom multiplier"),
                    )
                    .changed();
                ui.small("Images are fitted to the panel first, then scaled by this multiplier.");
                ui.small("Original and processed views share the same zoom and pan state.");
            });

        if preview_dirty && self.original.is_some() {
            self.render_preview(ctx, "Updated preview");
        }

        if view_dirty {
            ctx.request_repaint();
        }
    }

    pub(super) fn draw_preview_layout(&mut self, ui: &mut egui::Ui) {
        let available_height = ui.available_height();

        if self.show_analysis_panels {
            let image_height = (available_height * 0.22).clamp(90.0, 150.0);
            let histogram_height = (available_height * 0.34).clamp(180.0, 260.0);
            let projection_height = (available_height * 0.42).clamp(220.0, 340.0);

            ScrollArea::vertical()
                .id_salt("analysis_preview_scroll")
                .show(ui, |ui| {
                    self.draw_texture_row(ui, image_height);
                    ui.separator();
                    self.draw_histogram_panel(ui, histogram_height);
                    ui.separator();
                    self.draw_projection_panel(ui, projection_height);
                });
        } else {
            let image_height = available_height.max(240.0);
            self.draw_texture_row(ui, image_height);
        }
    }

    fn draw_texture_row(&mut self, ui: &mut egui::Ui, height: f32) {
        let original_texture = self.original_texture.as_ref();
        let processed_texture = self.processed_texture.as_ref();
        let zoom = self.preview_zoom;
        let mut synced_offset = self.preview_scroll;

        ui.columns(2, |columns| {
            synced_offset = draw_texture_panel(
                &mut columns[0],
                "Original",
                "original_preview_scroll",
                original_texture,
                height,
                zoom,
                synced_offset,
            );
            synced_offset = draw_texture_panel(
                &mut columns[1],
                "Processed",
                "processed_preview_scroll",
                processed_texture,
                height,
                zoom,
                synced_offset,
            );
        });

        self.preview_scroll = synced_offset;
    }

    fn draw_histogram_panel(&self, ui: &mut egui::Ui, height: f32) {
        ui.heading("Histogram");

        let Some(analysis) = &self.analysis else {
            ui.label("No image loaded");
            return;
        };

        let hist_bars: Vec<Bar> = analysis
            .histogram
            .iter()
            .enumerate()
            .map(|(idx, value)| Bar::new(idx as f64, *value as f64))
            .collect();

        Plot::new("histogram_plot")
            .view_aspect(2.0)
            .height((height - 28.0).max(1.0))
            .allow_zoom(false)
            .allow_drag(false)
            .allow_scroll(false)
            .show(ui, |plot_ui| {
                plot_ui.bar_chart(BarChart::new("Histogram", hist_bars));
            });
    }

    fn draw_projection_panel(&self, ui: &mut egui::Ui, height: f32) {
        ui.heading("Projections");

        let Some(analysis) = &self.analysis else {
            ui.label("No image loaded");
            return;
        };

        let plot_spacing = ui.spacing().item_spacing.y;
        let plot_height = ((height - 56.0 - plot_spacing) / 2.0).max(1.0);

        ui.label("Horizontal");
        Plot::new("horizontal_projection")
            .height(plot_height)
            .allow_zoom(false)
            .allow_drag(false)
            .allow_scroll(false)
            .show(ui, |plot_ui| {
                plot_ui.line(Line::new(
                    "Horizontal projection",
                    analysis.horizontal_points.as_slice(),
                ));
            });

        ui.add_space(plot_spacing);
        ui.label("Vertical");
        Plot::new("vertical_projection")
            .height(plot_height)
            .allow_zoom(false)
            .allow_drag(false)
            .allow_scroll(false)
            .show(ui, |plot_ui| {
                plot_ui.line(Line::new(
                    "Vertical projection",
                    analysis.vertical_points.as_slice(),
                ));
            });
    }
}

fn draw_texture_panel(
    ui: &mut egui::Ui,
    title: &str,
    id_salt: &str,
    texture: Option<&TextureHandle>,
    height: f32,
    zoom: f32,
    scroll_offset: Vec2,
) -> Vec2 {
    ui.heading(title);

    let output = ScrollArea::both()
        .id_salt(id_salt)
        .max_height(height)
        .scroll_offset(scroll_offset)
        .show(ui, |ui| {
            if let Some(texture) = texture {
                let texture_size = texture.size_vec2();
                let viewport = Vec2::new(ui.available_width().max(1.0), height.max(1.0));
                let fit_scale = (viewport.x / texture_size.x)
                    .min(viewport.y / texture_size.y)
                    .min(1.0);
                let draw_scale = (fit_scale * zoom).max(0.01);

                ui.add(egui::Image::from_texture(texture).fit_to_original_size(draw_scale));
            } else {
                ui.label("No image loaded");
            }
        });

    output.state.offset
}
