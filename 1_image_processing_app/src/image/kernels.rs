use super::ProcessingError;

pub const AVERAGING_3X3: [f32; 9] = [1.0; 9];
pub const GAUSSIAN_3X3: [f32; 9] = [1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0];
pub const SHARPEN_3X3: [f32; 9] = [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0];

pub fn parse_kernel(input: &str) -> Result<(Vec<f32>, usize), ProcessingError> {
    let rows: Vec<Vec<f32>> = input
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.split(|c: char| c.is_whitespace() || c == ',' || c == ';')
                .filter(|item| !item.trim().is_empty())
                .map(|item| {
                    item.trim()
                        .parse::<f32>()
                        .map_err(|_| ProcessingError::KernelParse(item.trim().to_owned()))
                })
                .collect::<Result<Vec<f32>, ProcessingError>>()
        })
        .collect::<Result<Vec<Vec<f32>>, ProcessingError>>()?;

    if rows.is_empty() {
        return Err(ProcessingError::InvalidKernel);
    }

    let width = rows[0].len();
    if width == 0 || rows.iter().any(|row| row.len() != width) {
        return Err(ProcessingError::InvalidKernel);
    }

    if rows.len() != width || width < 3 || (width & 1) == 0 {
        return Err(ProcessingError::InvalidKernel);
    }

    let mut kernel = Vec::with_capacity(width * width);
    for row in rows {
        kernel.extend(row);
    }

    Ok((kernel, width))
}

#[cfg(test)]
mod tests {
    use super::{GAUSSIAN_3X3, parse_kernel};
    use crate::image::ProcessingError;

    #[test]
    fn parses_square_kernel_text() {
        let (kernel, size) = parse_kernel("1 2 1\n2 4 2\n1 2 1").unwrap();
        assert_eq!(size, 3);
        assert_eq!(kernel, GAUSSIAN_3X3);
    }

    #[test]
    fn parses_comma_and_semicolon_separated_kernel_text() {
        let (kernel, size) = parse_kernel("1, 0, -1;\n1, 0, -1;\n1, 0, -1").unwrap();

        assert_eq!(size, 3);
        assert_eq!(kernel, vec![1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, -1.0]);
    }

    #[test]
    fn rejects_non_square_kernels() {
        let err = parse_kernel("1 1 1\n1 1 1").unwrap_err();

        assert!(matches!(err, ProcessingError::InvalidKernel));
    }
}
