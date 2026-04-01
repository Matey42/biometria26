use super::ImageData;

pub struct AnalysisData {
    pub histogram: [u32; 256],
    pub horizontal_projection: Vec<u32>,
    pub vertical_projection: Vec<u32>,
}

impl AnalysisData {
    pub fn from_image(image: &ImageData) -> Self {
        let mut histogram = [0_u32; 256];
        let mut horizontal_projection = vec![0_u32; image.height];
        let mut vertical_projection = vec![0_u32; image.width];
        let row_stride = image.width * 3;

        for (y, row) in image.data.chunks_exact(row_stride).enumerate() {
            let mut row_sum = 0_u32;

            for (x, pixel) in row.chunks_exact(3).enumerate() {
                let gray = ((pixel[0] as u16 + pixel[1] as u16 + pixel[2] as u16) / 3) as u8;
                let gray_u32 = gray as u32;

                histogram[gray as usize] += 1;
                row_sum += gray_u32;
                vertical_projection[x] += gray_u32;
            }

            horizontal_projection[y] = row_sum;
        }

        Self {
            histogram,
            horizontal_projection,
            vertical_projection,
        }
    }
}

impl ImageData {
    pub fn analysis(&self) -> AnalysisData {
        AnalysisData::from_image(self)
    }
}

#[cfg(test)]
mod tests {
    use super::{AnalysisData, ImageData};

    #[test]
    fn computes_histogram_and_projections_in_one_pass() {
        let image = ImageData {
            width: 2,
            height: 2,
            data: vec![
                0, 0, 0, 255, 255, 255, //
                30, 30, 30, 60, 60, 60,
            ],
        };

        let analysis = AnalysisData::from_image(&image);

        assert_eq!(analysis.histogram[0], 1);
        assert_eq!(analysis.histogram[30], 1);
        assert_eq!(analysis.histogram[60], 1);
        assert_eq!(analysis.histogram[255], 1);
        assert_eq!(analysis.horizontal_projection, vec![255, 90]);
        assert_eq!(analysis.vertical_projection, vec![30, 315]);
    }
}
