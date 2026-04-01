use crate::image::ImageData;

pub(super) fn grayscale_values(image: &ImageData) -> Vec<u8> {
    image
        .data
        .chunks_exact(3)
        .map(|pixel| ((pixel[0] as u16 + pixel[1] as u16 + pixel[2] as u16) / 3) as u8)
        .collect()
}

pub(super) fn from_grayscale(width: usize, height: usize, gray: &[u8]) -> ImageData {
    let mut data = vec![0_u8; width * height * 3];

    for (pixel, value) in data.chunks_exact_mut(3).zip(gray.iter().copied()) {
        pixel.fill(value);
    }

    ImageData {
        width,
        height,
        data,
    }
}
