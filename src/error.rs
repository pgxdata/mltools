use thiserror::Error;

#[derive(Debug, Error)]
pub enum MltoolsError {
    #[error("Profile not found: {0}")]
    ProfileNotFound(String),

    #[error("Model not found in local registry: {0}")]
    ModelNotFound(String),

    #[error(
        "No compatible installed runtime found for format '{format}'. Installed: {installed:?}"
    )]
    NoCompatibleRuntime {
        format: String,
        installed: Vec<String>,
    },

    #[error("Invalid configuration in {path}: {message}")]
    InvalidConfig { path: String, message: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("YAML parse error: {0}")]
    Yaml(#[from] serde_yaml::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, MltoolsError>;
