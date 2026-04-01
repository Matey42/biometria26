use std::time::Duration;

use eframe::egui;

#[derive(Default)]
pub struct PerformanceStats {
    smoothed_frame_ms: f32,
    smoothed_fps: f32,
    cpu_ms: Option<f32>,
    last_operation_ms: Option<f32>,
}

impl PerformanceStats {
    pub fn update(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let dt = ctx.input(|input| input.stable_dt).max(1.0 / 240.0);
        let frame_ms = dt * 1_000.0;

        if self.smoothed_frame_ms == 0.0 {
            self.smoothed_frame_ms = frame_ms;
        } else {
            const SMOOTHING: f32 = 0.1;
            self.smoothed_frame_ms =
                self.smoothed_frame_ms * (1.0 - SMOOTHING) + frame_ms * SMOOTHING;
        }

        self.smoothed_fps = 1_000.0 / self.smoothed_frame_ms.max(f32::EPSILON);
        self.cpu_ms = frame.info().cpu_usage.map(|seconds| seconds * 1_000.0);
    }

    pub fn record_operation(&mut self, duration: Duration) {
        self.last_operation_ms = Some(duration.as_secs_f32() * 1_000.0);
    }

    pub fn fps(&self) -> f32 {
        self.smoothed_fps
    }

    pub fn frame_ms(&self) -> f32 {
        self.smoothed_frame_ms
    }

    pub fn cpu_ms(&self) -> Option<f32> {
        self.cpu_ms
    }

    pub fn last_operation_ms(&self) -> Option<f32> {
        self.last_operation_ms
    }
}
