use thiserror::Error;

#[derive(Debug, Error)]
pub enum SimError {
    #[error("invalid path: {0}")]
    InvalidPath(String),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid track definition: {0}")]
    InvalidTrack(String),
    #[error("invalid roster definition: {0}")]
    InvalidRoster(String),
    #[error("invalid car index: {0}")]
    InvalidCarIndex(usize),
    #[error("invalid model: {0}")]
    InvalidModel(String),
}

pub type SimResult<T> = Result<T, SimError>;
