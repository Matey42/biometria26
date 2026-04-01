use crate::image::ImageData;

use super::common::{from_grayscale, grayscale_values};

impl ImageData {
    pub fn roberts_edge(&self) -> Self {
        let gray = grayscale_values(self);
        let mut output = vec![0_u8; self.width * self.height];

        if self.width < 2 || self.height < 2 {
            return from_grayscale(self.width, self.height, &output);
        }

        for y in 0..(self.height - 1) {
            for x in 0..(self.width - 1) {
                let p = gray[y * self.width + x] as i16;
                let p_diag = gray[(y + 1) * self.width + (x + 1)] as i16;
                let p_right = gray[y * self.width + (x + 1)] as i16;
                let p_down = gray[(y + 1) * self.width + x] as i16;

                let gx = p - p_diag;
                let gy = p_right - p_down;
                output[y * self.width + x] = (gx.abs() + gy.abs()).clamp(0, 255) as u8;
            }
        }

        from_grayscale(self.width, self.height, &output)
    }

    pub fn sobel_edge(&self) -> Self {
        const GX: [i32; 9] = [-1, 0, 1, -2, 0, 2, -1, 0, 1];
        const GY: [i32; 9] = [-1, -2, -1, 0, 0, 0, 1, 2, 1];

        self.gradient_edge(&GX, &GY)
    }

    pub fn prewitt_edge(&self) -> Self {
        const GX: [i32; 9] = [-1, 0, 1, -1, 0, 1, -1, 0, 1];
        const GY: [i32; 9] = [-1, -1, -1, 0, 0, 0, 1, 1, 1];

        self.gradient_edge(&GX, &GY)
    }

    pub fn laplacian_edge(&self, diagonal: bool) -> Self {
        let gray = grayscale_values(self);
        let mut output = vec![0_u8; self.width * self.height];

        if self.width < 3 || self.height < 3 {
            return from_grayscale(self.width, self.height, &output);
        }

        for y in 1..(self.height - 1) {
            for x in 1..(self.width - 1) {
                let response = laplacian_response_gray(&gray, self.width, x, y, diagonal);
                output[y * self.width + x] = response.abs().clamp(0, 255) as u8;
            }
        }

        from_grayscale(self.width, self.height, &output)
    }

    pub fn laplacian_sharpen(&self, diagonal: bool, strength: f32) -> Self {
        if strength <= f32::EPSILON {
            return self.clone();
        }

        let mut output = self.data.clone();
        let row_stride = self.width * 3;

        if self.width < 3 || self.height < 3 {
            return Self {
                width: self.width,
                height: self.height,
                data: output,
            };
        }

        for y in 1..(self.height - 1) {
            for x in 1..(self.width - 1) {
                let out_pixel = y * row_stride + x * 3;

                for channel in 0..3 {
                    let response =
                        laplacian_response_channel(&self.data, self.width, x, y, channel, diagonal);
                    let sharpened =
                        self.data[out_pixel + channel] as f32 + strength * response as f32;
                    output[out_pixel + channel] = sharpened.clamp(0.0, 255.0) as u8;
                }
            }
        }

        Self {
            width: self.width,
            height: self.height,
            data: output,
        }
    }

    fn gradient_edge(&self, gx_kernel: &[i32; 9], gy_kernel: &[i32; 9]) -> Self {
        let gray = grayscale_values(self);
        let mut output = vec![0_u8; self.width * self.height];

        if self.width < 3 || self.height < 3 {
            return from_grayscale(self.width, self.height, &output);
        }

        for y in 1..(self.height - 1) {
            for x in 1..(self.width - 1) {
                let mut gx = 0_i32;
                let mut gy = 0_i32;
                let mut kernel_idx = 0;

                for ky in -1..=1 {
                    for kx in -1..=1 {
                        let src_x = (x as isize + kx) as usize;
                        let src_y = (y as isize + ky) as usize;
                        let value = gray[src_y * self.width + src_x] as i32;

                        gx += value * gx_kernel[kernel_idx];
                        gy += value * gy_kernel[kernel_idx];
                        kernel_idx += 1;
                    }
                }

                output[y * self.width + x] = (gx as f32).hypot(gy as f32).clamp(0.0, 255.0) as u8;
            }
        }

        from_grayscale(self.width, self.height, &output)
    }
}

fn laplacian_response_gray(gray: &[u8], width: usize, x: usize, y: usize, diagonal: bool) -> i32 {
    let center = gray[y * width + x] as i32;
    let north = gray[(y - 1) * width + x] as i32;
    let south = gray[(y + 1) * width + x] as i32;
    let west = gray[y * width + (x - 1)] as i32;
    let east = gray[y * width + (x + 1)] as i32;

    if diagonal {
        let north_west = gray[(y - 1) * width + (x - 1)] as i32;
        let north_east = gray[(y - 1) * width + (x + 1)] as i32;
        let south_west = gray[(y + 1) * width + (x - 1)] as i32;
        let south_east = gray[(y + 1) * width + (x + 1)] as i32;

        8 * center - north - south - west - east - north_west - north_east - south_west - south_east
    } else {
        4 * center - north - south - west - east
    }
}

fn laplacian_response_channel(
    data: &[u8],
    width: usize,
    x: usize,
    y: usize,
    channel: usize,
    diagonal: bool,
) -> i32 {
    let row_stride = width * 3;
    let center_idx = y * row_stride + x * 3 + channel;
    let center = data[center_idx] as i32;
    let north = data[(y - 1) * row_stride + x * 3 + channel] as i32;
    let south = data[(y + 1) * row_stride + x * 3 + channel] as i32;
    let west = data[y * row_stride + (x - 1) * 3 + channel] as i32;
    let east = data[y * row_stride + (x + 1) * 3 + channel] as i32;

    if diagonal {
        let north_west = data[(y - 1) * row_stride + (x - 1) * 3 + channel] as i32;
        let north_east = data[(y - 1) * row_stride + (x + 1) * 3 + channel] as i32;
        let south_west = data[(y + 1) * row_stride + (x - 1) * 3 + channel] as i32;
        let south_east = data[(y + 1) * row_stride + (x + 1) * 3 + channel] as i32;

        8 * center - north - south - west - east - north_west - north_east - south_west - south_east
    } else {
        4 * center - north - south - west - east
    }
}

#[cfg(test)]
mod tests {
    use super::ImageData;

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
    fn prewitt_detects_a_vertical_edge() {
        let image = grayscale_image(
            3,
            3,
            &[
                0, 255, 255, //
                0, 255, 255, //
                0, 255, 255,
            ],
        );

        let edge = image.prewitt_edge();

        assert_eq!(edge.data[12], 255);
        assert_eq!(edge.data[13], 255);
        assert_eq!(edge.data[14], 255);
    }

    #[test]
    fn laplacian_edge_highlights_a_center_impulse() {
        let image = grayscale_image(
            3,
            3,
            &[
                0, 0, 0, //
                0, 255, 0, //
                0, 0, 0,
            ],
        );

        let edge = image.laplacian_edge(false);

        assert_eq!(edge.data[12], 255);
        assert_eq!(edge.data[13], 255);
        assert_eq!(edge.data[14], 255);
    }

    #[test]
    fn laplacian_sharpen_boosts_the_center_pixel() {
        let image = grayscale_image(
            3,
            3,
            &[
                50, 50, 50, //
                50, 120, 50, //
                50, 50, 50,
            ],
        );

        let sharpened = image.laplacian_sharpen(false, 0.5);

        assert!(sharpened.data[12] > image.data[12]);
    }
}
