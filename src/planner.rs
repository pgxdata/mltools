use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

use crate::config::model::ModelMetadata;
use crate::config::profile::{HardwareProfile, ParamMap, RuntimeKind};
use crate::config::recipe::ModelRecipe;

/// Find the best matching `ModelRecipe` for a given `ModelMetadata`.
pub fn find_matching_recipe<'a>(
    model: &ModelMetadata,
    recipes: &'a BTreeMap<String, ModelRecipe>,
) -> Option<&'a ModelRecipe> {
    recipes.values().find(|r| recipe_matches(model, r))
}

fn recipe_matches(model: &ModelMetadata, recipe: &ModelRecipe) -> bool {
    let m = &recipe.match_rule;

    if !m.format.is_empty() && !m.format.contains(&model.format) {
        return false;
    }
    if let Some(pat) = &m.model_id_regex {
        let Ok(re) = Regex::new(pat) else {
            return false;
        };
        let source_str = model.source.to_string();
        if !re.is_match(&model.name) && !re.is_match(&source_str) {
            return false;
        }
    }
    if let Some(arch) = &m.architecture
        && model.architecture.as_deref() != Some(arch.as_str())
    {
        return false;
    }
    if let Some(fam) = &m.model_family
        && !model
            .model_family
            .as_deref()
            .is_some_and(|f| f.eq_ignore_ascii_case(fam))
    {
        return false;
    }
    if let Some([min_b, max_b]) = m.params_b_range {
        let Some(p) = model.params_b else {
            return false;
        };
        if p < min_b || p > max_b {
            return false;
        }
    }

    true
}

/// Tracks where each resolved parameter value originated (`--explain`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedParam {
    pub value: Value,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub model_name: String,
    pub profile_id: String,
    pub runtime: RuntimeKind,
    pub matched_recipe_id: Option<String>,
    pub params: BTreeMap<String, ResolvedParam>,
}

/// Resolve an ExecutionPlan, preferring runtimes that are actually installed on the host
/// while preserving precedence: CLI -> recipe.by_profile -> recipe.by_tier -> profile.runtime_preference.
pub fn resolve_plan_with_installed(
    model: &ModelMetadata,
    profile: &HardwareProfile,
    recipe: Option<&ModelRecipe>,
    cli_runtime: Option<RuntimeKind>,
    cli_overrides: &ParamMap,
    installed: &[RuntimeKind],
) -> ExecutionPlan {
    let selected = if cli_runtime.is_some() || installed.is_empty() {
        cli_runtime
    } else {
        let recipe_by_profile_rt = recipe
            .and_then(|r| r.overrides.by_profile.get(&profile.metadata.id))
            .and_then(|m| m.get(&model.format))
            .and_then(|o| o.runtime);
        let recipe_by_tier_rt = recipe
            .and_then(|r| r.overrides.by_tier.get(&profile.metadata.tier))
            .and_then(|m| m.get(&model.format))
            .and_then(|o| o.runtime);

        let mut candidates = Vec::new();
        if let Some(rt) = recipe_by_profile_rt {
            candidates.push(rt);
        }
        if let Some(rt) = recipe_by_tier_rt {
            candidates.push(rt);
        }
        if let Some(prefs) = profile.runtime_preference.get(&model.format) {
            candidates.extend(prefs.iter().copied());
        }

        candidates.into_iter().find(|rt| installed.contains(rt))
    };
    resolve_plan(model, profile, recipe, selected, cli_overrides)
}

/// Resolve an ExecutionPlan using deterministic 3-layer Deep Merge precedence:
/// 1. HardwareProfile.defaults.<runtime>
/// 2. Heuristic Planner (based on hardware memory + model metadata)
/// 3. ModelRecipe.overrides.by_tier.<tier>
/// 4. ModelRecipe.overrides.by_profile.<profile_id>
/// 5. CLI / Env Overrides
pub fn resolve_plan(
    model: &ModelMetadata,
    profile: &HardwareProfile,
    recipe: Option<&ModelRecipe>,
    cli_runtime: Option<RuntimeKind>,
    cli_overrides: &ParamMap,
) -> ExecutionPlan {
    // 1. Determine target runtime
    let recipe_by_tier = recipe.and_then(|r| {
        r.overrides
            .by_tier
            .get(&profile.metadata.tier)
            .and_then(|m| m.get(&model.format))
    });
    let recipe_by_profile = recipe.and_then(|r| {
        r.overrides
            .by_profile
            .get(&profile.metadata.id)
            .and_then(|m| m.get(&model.format))
    });

    let runtime = cli_runtime
        .or_else(|| recipe_by_profile.and_then(|o| o.runtime))
        .or_else(|| recipe_by_tier.and_then(|o| o.runtime))
        .or_else(|| {
            profile
                .runtime_preference
                .get(&model.format)
                .and_then(|prefs| prefs.first().copied())
        })
        .unwrap_or(RuntimeKind::LlamaCpp);

    let mut params: BTreeMap<String, ResolvedParam> = BTreeMap::new();

    // Layer 1: HardwareProfile.defaults.<runtime>
    if let Some(defaults) = profile.defaults.get(&runtime) {
        let src = format!("profile:{}.defaults", profile.metadata.id);
        merge_params(&mut params, defaults, &src);
    }

    // Layer 2: Heuristic Planner
    let heuristic = compute_heuristics(model, profile, runtime);
    merge_params(&mut params, &heuristic, "heuristic");

    // Layer 3a: ModelRecipe.overrides.by_tier
    if let Some(ov) = recipe_by_tier {
        let recipe_id = recipe.map(|r| r.metadata.id.as_str()).unwrap_or("unknown");
        let src = format!("recipe:{recipe_id}.by_tier({})", profile.metadata.tier);
        merge_params(&mut params, &ov.params, &src);
    }

    // Layer 3b: ModelRecipe.overrides.by_profile
    if let Some(ov) = recipe_by_profile {
        let recipe_id = recipe.map(|r| r.metadata.id.as_str()).unwrap_or("unknown");
        let src = format!("recipe:{recipe_id}.by_profile({})", profile.metadata.id);
        merge_params(&mut params, &ov.params, &src);
    }

    // Layer 4: CLI Overrides
    merge_params(&mut params, cli_overrides, "cli");

    ExecutionPlan {
        model_name: model.name.clone(),
        profile_id: profile.metadata.id.clone(),
        runtime,
        matched_recipe_id: recipe.map(|r| r.metadata.id.clone()),
        params,
    }
}

fn merge_params(target: &mut BTreeMap<String, ResolvedParam>, incoming: &ParamMap, source: &str) {
    for (k, v) in incoming {
        target.insert(
            k.clone(),
            ResolvedParam {
                value: v.clone(),
                source: source.to_string(),
            },
        );
    }
}

/// Heuristic-First parameter estimation from hardware memory & model metadata.
fn compute_heuristics(
    model: &ModelMetadata,
    profile: &HardwareProfile,
    runtime: RuntimeKind,
) -> ParamMap {
    let mut map = ParamMap::new();
    let usable_gb = profile.hardware.memory.usable_gb();
    let model_gb = (model.size_bytes as f64) / (1024.0 * 1024.0 * 1024.0);

    // Default context_size heuristic
    let ctx = if usable_gb >= 64.0 {
        32768
    } else if usable_gb >= 20.0 {
        16384
    } else {
        8192
    };
    let capped_ctx = model.max_context_size.map(|m| m.min(ctx)).unwrap_or(ctx);
    map.insert("context_size".to_string(), Value::from(capped_ctx));

    // GPU layers heuristic for llama.cpp / ollama
    if matches!(runtime, RuntimeKind::LlamaCpp | RuntimeKind::Ollama) {
        if profile.hardware.gpu_count == 0 {
            map.insert("gpu_layers".to_string(), Value::from(0));
        } else if model_gb <= usable_gb * 0.85 {
            map.insert("gpu_layers".to_string(), Value::from(-1));
        } else if let Some(layers) = model.num_layers {
            let ratio = (usable_gb * 0.80 / model_gb.max(0.1)).clamp(0.0, 1.0);
            let offload = ((layers as f64) * ratio).floor() as u32;
            map.insert("gpu_layers".to_string(), Value::from(offload));
        }
    }

    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::load_profiles;
    use crate::config::load_recipes;
    use crate::config::model::{ModelFormat, ModelSource};
    use chrono::Utc;
    use std::path::PathBuf;

    #[test]
    fn test_deep_merge_precedence() {
        let profiles = load_profiles().expect("load built-in profiles");
        let recipes = load_recipes().expect("load built-in recipes");
        let dgx = profiles.get("dgx-spark").expect("dgx-spark profile");
        let recipe = recipes.get("qwen2.5-72b-instruct");

        let model = ModelMetadata {
            name: "qwen72b".to_string(),
            format: ModelFormat::Gguf,
            source: ModelSource::Local {
                original_path: PathBuf::from("/models/qwen72b.gguf"),
                symlink: true,
            },
            local_path: PathBuf::from("/models/qwen72b.gguf"),
            size_bytes: 42 * 1024 * 1024 * 1024,
            architecture: Some("qwen2".to_string()),
            model_family: Some("qwen2.5".to_string()),
            params_b: Some(72.0),
            num_layers: Some(80),
            max_context_size: Some(32768),
            quantization: Some("Q4_K_M".to_string()),
            sha256: None,
            registered_at: Utc::now(),
            last_used_at: None,
        };

        let mut cli = ParamMap::new();
        cli.insert("context_size".to_string(), Value::from(65536));

        let plan = resolve_plan(&model, dgx, recipe, None, &cli);
        assert_eq!(plan.runtime, RuntimeKind::LlamaCpp);
        // Inherited from dgx-spark.defaults
        assert_eq!(plan.params["flash_attn"].value, Value::from(true));
        assert_eq!(
            plan.params["flash_attn"].source,
            "profile:dgx-spark.defaults"
        );
        // Overridden by recipe.by_profile
        assert_eq!(plan.params["gpu_layers"].value, Value::from(-1));
        assert_eq!(
            plan.params["gpu_layers"].source,
            "recipe:qwen2.5-72b-instruct.by_profile(dgx-spark)"
        );
        // Overridden by CLI
        assert_eq!(plan.params["context_size"].value, Value::from(65536));
        assert_eq!(plan.params["context_size"].source, "cli");
    }
}
