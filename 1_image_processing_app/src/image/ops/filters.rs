use crate::image::{ImageData, ProcessingError};

impl ImageData {
    pub fn convolve(
        &self,
        kernel: &[f32],
        size: usize,
        normalize: bool,
    ) -> Result<Self, ProcessingError> {
        if size < 3 || (size & 1) == 0 || kernel.len() != size * size {
            return Err(ProcessingError::InvalidKernel);
        }

        let mut output = vec![0_u8; self.data.len()];
        let radius = (size / 2) as isize;
        let max_x = self.width as isize - 1;
        let max_y = self.height as isize - 1;
        let row_stride = self.width * 3;
        let weight_sum: f32 = kernel.iter().sum();
        let divisor = if normalize && weight_sum.abs() > f32::EPSILON {
            weight_sum
        } else {
            1.0
        };

        for y in 0..self.height {
            let out_row = y * row_stride;

            for x in 0..self.width {
                let out_pixel = out_row + x * 3;

                for channel in 0..3 {
                    let mut acc = 0.0;

                    for ky in 0..size {
                        let src_y = (y as isize + ky as isize - radius).clamp(0, max_y) as usize;
                        let src_row = src_y * row_stride;
                        let kernel_row = ky * size;

                        for kx in 0..size {
                            let src_x =
                                (x as isize + kx as isize - radius).clamp(0, max_x) as usize;
                            let src_idx = src_row + src_x * 3 + channel;
                            acc += self.data[src_idx] as f32 * kernel[kernel_row + kx];
                        }
                    }

                    output[out_pixel + channel] = (acc / divisor).round().clamp(0.0, 255.0) as u8;
                }
            }
        }

        Ok(Self {
            width: self.width,
            height: self.height,
            data: output,
        })
    }

    pub fn median_filter(&self, size: usize) -> Result<Self, ProcessingError> {
        if size < 3 || (size & 1) == 0 {
            return Err(ProcessingError::InvalidNeighborhood);
        }

        let mut output = vec![0_u8; self.data.len()];
        let mut window = Vec::with_capacity(size * size);
        let radius = (size / 2) as isize;
        let max_x = self.width as isize - 1;
        let max_y = self.height as isize - 1;
        let row_stride = self.width * 3;

        for y in 0..self.height {
            for x in 0..self.width {
                let out_pixel = y * row_stride + x * 3;

                for channel in 0..3 {
                    window.clear();

                    for ky in 0..size {
                        let src_y = (y as isize + ky as isize - radius).clamp(0, max_y) as usize;
                        let src_row = src_y * row_stride;

                        for kx in 0..size {
                            let src_x =
                                (x as isize + kx as isize - radius).clamp(0, max_x) as usize;
                            window.push(self.data[src_row + src_x * 3 + channel]);
                        }
                    }

                    window.sort_unstable();
                    output[out_pixel + channel] = window[window.len() / 2];
                }
            }
        }

        Ok(Self {
            width: self.width,
            height: self.height,
            data: output,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ImageData;
    use crate::image::ProcessingError;

    fn grayscale_image(width: usize, height: usize, values: &[u8]) -> ImageData {
        let mut data = Vec::with_capacity(width * height * 3);

        for value in values {
            data.extend([*value, *value, *value]);
        }

        ImageData {
            width,
            height,
            data,
        }
    }

    #[test]
    fn median_filter_removes_a_single_impulse() {
        let image = grayscale_image(
            3,
            3,
            &[
                10, 10, 10, //
                10, 255, 10, //
                10, 10, 10,
            ],
        );

        let filtered = image.median_filter(3).unwrap();

        assert_eq!(filtered.data[12], 10);
        assert_eq!(filtered.data[13], 10);
        assert_eq!(filtered.data[14], 10);
    }

    #[test]
    fn median_filter_rejects_even_windows() {
        let image = grayscale_image(1, 1, &[50]);

        let err = image.median_filter(4).unwrap_err();

        assert!(matches!(err, ProcessingError::InvalidNeighborhood));
    }
}
