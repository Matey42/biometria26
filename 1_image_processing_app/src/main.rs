mod app;
mod image;

use app::ImageProcessingApp;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default().with_inner_size([1400.0, 900.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Image Processing Application",
        options,
        Box::new(|_cc| Ok(Box::new(ImageProcessingApp::default()))),
    )
}
