use crate::image::ImageData;

impl ImageData {
    pub fn add_salt_and_pepper_noise(&mut self, density: f32, seed: u64) {
        let density = density.clamp(0.0, 1.0);
        if density <= f32::EPSILON {
            return;
        }

        let mut rng = XorShift64::new(seed);

        for pixel in self.data.chunks_exact_mut(3) {
            if rng.next_f32() <= density {
                let value = if rng.next_f32() < 0.5 { 0 } else { 255 };
                pixel.fill(value);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        (x >> 32) as u32
    }

    fn next_f32(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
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
    fn salt_and_pepper_noise_is_seeded() {
        let mut first = grayscale_image(2, 2, &[128, 128, 128, 128]);
        let mut second = first.clone();

        first.add_salt_and_pepper_noise(1.0, 42);
        second.add_salt_and_pepper_noise(1.0, 42);

        assert_eq!(first.data, second.data);
        assert!(first.data.iter().all(|value| *value == 0 || *value == 255));
    }
}
