use image::{DynamicImage, RgbImage};

use super::ProcessingError;

#[derive(Clone, Debug)]
pub struct ImageData {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl ImageData {
    pub fn from_dynamic(image: DynamicImage) -> Result<Self, ProcessingError> {
        let rgb = image.to_rgb8();
        let (w, h) = rgb.dimensions();
        let width = usize::try_from(w).map_err(|_| ProcessingError::ImageTooLarge)?;
        let height = usize::try_from(h).map_err(|_| ProcessingError::ImageTooLarge)?;

        Ok(Self {
            width,
            height,
            data: rgb.into_raw(),
        })
    }

    pub fn to_rgb_image(&self) -> Result<RgbImage, ProcessingError> {
        RgbImage::from_raw(self.width as u32, self.height as u32, self.data.clone())
            .ok_or(ProcessingError::BufferCreation)
    }
}
