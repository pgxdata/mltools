use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    Gguf,
    Safetensors,
    Mlx,
    Onnx,
    Pytorch,
}

impl fmt::Display for ModelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf => write!(f, "gguf"),
            Self::Safetensors => write!(f, "safetensors"),
            Self::Mlx => write!(f, "mlx"),
            Self::Onnx => write!(f, "onnx"),
            Self::Pytorch => write!(f, "pytorch"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ModelSource {
    HuggingFace {
        repo_id: String,
        #[serde(default)]
        file: Option<String>,
        #[serde(default)]
        revision: Option<String>,
    },
    Url {
        url: String,
    },
    Local {
        original_path: PathBuf,
        symlink: bool,
    },
}

impl fmt::Display for ModelSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HuggingFace { repo_id, file, .. } => match file {
                Some(file_name) => write!(f, "hf://{repo_id}/{file_name}"),
                None => write!(f, "hf://{repo_id}"),
            },
            Self::Url { url } => write!(f, "{url}"),
            Self::Local { original_path, .. } => write!(f, "{}", original_path.display()),
        }
    }
}

/// Auto-extracted and stored model metadata (Layer 2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub name: String,
    pub format: ModelFormat,
    pub source: ModelSource,
    pub local_path: PathBuf,
    pub size_bytes: u64,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub model_family: Option<String>,
    #[serde(default)]
    pub params_b: Option<f64>,
    #[serde(default)]
    pub num_layers: Option<u32>,
    #[serde(default)]
    pub max_context_size: Option<u32>,
    #[serde(default)]
    pub quantization: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    pub registered_at: DateTime<Utc>,
    #[serde(default)]
    pub last_used_at: Option<DateTime<Utc>>,
}
