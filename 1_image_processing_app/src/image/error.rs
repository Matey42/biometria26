use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProcessingError {
    #[error("Kernel must be a square matrix with odd size (3x3, 5x5, ...)")]
    InvalidKernel,
    #[error("Neighborhood size must be an odd value (3x3, 5x5, ...)")]
    InvalidNeighborhood,
    #[error("Failed to parse kernel value: {0}")]
    KernelParse(String),
    #[error("Image is too large to process safely")]
    ImageTooLarge,
    #[error("Failed to create output image buffer")]
    BufferCreation,
}
