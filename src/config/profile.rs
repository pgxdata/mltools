use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

use super::model::ModelFormat;

/// Standardized hardware memory/capacity tiers (`by_tier`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HardwareTier {
    #[serde(rename = "cpu-only")]
    CpuOnly,
    #[serde(rename = "vram-8g")]
    Vram8g,
    #[serde(rename = "vram-12g")]
    Vram12g,
    #[serde(rename = "vram-16g")]
    Vram16g,
    #[serde(rename = "vram-24g")]
    Vram24g,
    #[serde(rename = "vram-32g")]
    Vram32g,
    #[serde(rename = "vram-48g")]
    Vram48g,
    #[serde(rename = "vram-80g")]
    Vram80g,
    #[serde(rename = "vram-141g")]
    Vram141g,
    #[serde(rename = "vram-192g")]
    Vram192g,
    #[serde(rename = "unified-32g")]
    Unified32g,
    #[serde(rename = "unified-64g")]
    Unified64g,
    #[serde(rename = "unified-128g")]
    Unified128g,
    #[serde(rename = "unified-256g")]
    Unified256g,
    #[serde(rename = "multi-gpu")]
    MultiGpu,
}

impl fmt::Display for HardwareTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::CpuOnly => "cpu-only",
            Self::Vram8g => "vram-8g",
            Self::Vram12g => "vram-12g",
            Self::Vram16g => "vram-16g",
            Self::Vram24g => "vram-24g",
            Self::Vram32g => "vram-32g",
            Self::Vram48g => "vram-48g",
            Self::Vram80g => "vram-80g",
            Self::Vram141g => "vram-141g",
            Self::Vram192g => "vram-192g",
            Self::Unified32g => "unified-32g",
            Self::Unified64g => "unified-64g",
            Self::Unified128g => "unified-128g",
            Self::Unified256g => "unified-256g",
            Self::MultiGpu => "multi-gpu",
        };
        write!(f, "{s}")
    }
}

/// Supported external inference runtimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RuntimeKind {
    #[serde(rename = "llama.cpp")]
    LlamaCpp,
    #[serde(rename = "ollama")]
    Ollama,
    #[serde(rename = "vllm")]
    Vllm,
    #[serde(rename = "sglang")]
    Sglang,
    #[serde(rename = "trtllm")]
    Trtllm,
    #[serde(rename = "mlx-lm")]
    MlxLm,
    #[serde(rename = "transformers")]
    Transformers,
}

impl fmt::Display for RuntimeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::LlamaCpp => "llama.cpp",
            Self::Ollama => "ollama",
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::Trtllm => "trtllm",
            Self::MlxLm => "mlx-lm",
            Self::Transformers => "transformers",
        };
        write!(f, "{s}")
    }
}

pub type ParamMap = BTreeMap<String, serde_json::Value>;

/// Layer 1: Hardware Profile configuration (`profiles/hardware/*.yaml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    #[serde(rename = "apiVersion")]
    pub api_version: String,
    pub kind: String,
    pub metadata: ProfileMetadata,
    #[serde(default)]
    pub detect: Option<DetectRules>,
    pub hardware: HardwareSpec,
    #[serde(default)]
    pub runtime_preference: BTreeMap<ModelFormat, Vec<RuntimeKind>>,
    #[serde(default)]
    pub defaults: BTreeMap<RuntimeKind, ParamMap>,
    #[serde(default)]
    pub concurrency: ConcurrencyPolicy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileMetadata {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    pub tier: HardwareTier,
    #[serde(default)]
    pub tags: Vec<String>,
}

impl ProfileMetadata {
    pub fn display_name(&self) -> &str {
        self.name.as_deref().unwrap_or(&self.id)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DetectRules {
    #[serde(default = "default_priority")]
    pub priority: u32,
    #[serde(default)]
    pub gpu: Option<GpuDetectRule>,
    #[serde(default)]
    pub memory: Option<MemoryDetectRule>,
}

fn default_priority() -> u32 {
    50
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDetectRule {
    pub vendor: Option<String>,
    pub name_regex: Option<String>,
    #[serde(default = "default_min_count")]
    pub min_count: u32,
}

fn default_min_count() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryDetectRule {
    pub unified: Option<bool>,
    pub min_total_gb: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareSpec {
    #[serde(default = "default_arch")]
    pub architecture: String,
    #[serde(default)]
    pub compute_capability: Option<String>,
    #[serde(default = "default_gpu_count")]
    pub gpu_count: u32,
    pub memory: MemorySpec,
    #[serde(default)]
    pub cpu: Option<CpuSpec>,
    pub backends: Vec<String>,
    #[serde(default)]
    pub precisions: Vec<String>,
    #[serde(default)]
    pub features: HardwareFeatures,
}

fn default_arch() -> String {
    "cpu".to_string()
}

fn default_gpu_count() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySpec {
    #[serde(rename = "type")]
    pub memory_type: String,
    pub total_gb: f64,
    #[serde(default = "default_usable_ratio")]
    pub usable_ratio: f64,
    #[serde(default)]
    pub bandwidth_gbps: Option<f64>,
}

fn default_usable_ratio() -> f64 {
    0.85
}

impl MemorySpec {
    pub fn usable_gb(&self) -> f64 {
        self.total_gb * self.usable_ratio
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuSpec {
    pub arch: Option<String>,
    pub cores: Option<u32>,
    pub recommended_threads: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HardwareFeatures {
    #[serde(default)]
    pub flash_attention: bool,
    #[serde(default)]
    pub fp8_kv_cache: bool,
    #[serde(default)]
    pub cuda_graph: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcurrencyPolicy {
    #[serde(default = "default_max_loaded")]
    pub max_loaded_models: u32,
    #[serde(default = "default_idle_ttl")]
    pub idle_unload_ttl: String,
    #[serde(default = "default_eviction")]
    pub eviction_policy: String,
}

impl Default for ConcurrencyPolicy {
    fn default() -> Self {
        Self {
            max_loaded_models: default_max_loaded(),
            idle_unload_ttl: default_idle_ttl(),
            eviction_policy: default_eviction(),
        }
    }
}

fn default_max_loaded() -> u32 {
    2
}

fn default_idle_ttl() -> String {
    "15m".to_string()
}

fn default_eviction() -> String {
    "lru".to_string()
}
