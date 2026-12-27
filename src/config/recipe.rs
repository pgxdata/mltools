use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::model::ModelFormat;
use super::profile::{HardwareTier, ParamMap, RuntimeKind};

/// Layer 3: Optional Model Recipe configuration (`profiles/recipes/*.yaml`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecipe {
    #[serde(rename = "apiVersion")]
    pub api_version: String,
    pub kind: String,
    pub metadata: RecipeMetadata,
    #[serde(rename = "match")]
    pub match_rule: RecipeMatch,
    #[serde(default)]
    pub model_defaults: ModelDefaults,
    #[serde(default)]
    pub overrides: RecipeOverrides,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecipeMetadata {
    pub id: String,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecipeMatch {
    #[serde(default)]
    pub model_id_regex: Option<String>,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub model_family: Option<String>,
    #[serde(default)]
    pub params_b_range: Option<[f64; 2]>,
    #[serde(default)]
    pub format: Vec<ModelFormat>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelDefaults {
    #[serde(default)]
    pub chat_template: Option<String>,
    #[serde(default)]
    pub tool_call_parser: Option<String>,
    #[serde(default)]
    pub recommended_ctx: Option<u32>,
    #[serde(default)]
    pub sampling: Option<SamplingDefaults>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingDefaults {
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub top_k: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecipeOverrides {
    #[serde(default)]
    pub by_profile: BTreeMap<String, BTreeMap<ModelFormat, RuntimeOverride>>,
    #[serde(default)]
    pub by_tier: BTreeMap<HardwareTier, BTreeMap<ModelFormat, RuntimeOverride>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeOverride {
    #[serde(default)]
    pub runtime: Option<RuntimeKind>,
    #[serde(default)]
    pub params: ParamMap,
}
