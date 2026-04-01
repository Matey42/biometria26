use crate::image::ImageData;

impl ImageData {
    pub fn grayscale_average(&mut self) {
        for pixel in self.data.chunks_exact_mut(3) {
            let gray = ((pixel[0] as u16 + pixel[1] as u16 + pixel[2] as u16) / 3) as u8;
            pixel.fill(gray);
        }
    }

    pub fn grayscale_luminance(&mut self) {
        for pixel in self.data.chunks_exact_mut(3) {
            let gray = (0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32)
                .round()
                .clamp(0.0, 255.0) as u8;
            pixel.fill(gray);
        }
    }

    pub fn adjust_brightness(&mut self, value: i32) {
        if value == 0 {
            return;
        }

        for channel in &mut self.data {
            *channel = ((*channel as i32) + value).clamp(0, 255) as u8;
        }
    }

    pub fn adjust_contrast(&mut self, factor: f32) {
        if (factor - 1.0).abs() <= f32::EPSILON {
            return;
        }

        for channel in &mut self.data {
            let transformed = ((*channel as f32 - 128.0) * factor + 128.0).round();
            *channel = transformed.clamp(0.0, 255.0) as u8;
        }
    }

    pub fn negative(&mut self) {
        for channel in &mut self.data {
            *channel = 255 - *channel;
        }
    }

    pub fn binarize(&mut self, threshold: u8) {
        for pixel in self.data.chunks_exact_mut(3) {
            let gray = ((pixel[0] as u16 + pixel[1] as u16 + pixel[2] as u16) / 3) as u8;
            let out = if gray < threshold { 0 } else { 255 };
            pixel.fill(out);
        }
    }
}
