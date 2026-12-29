pub mod model;
pub mod profile;
pub mod recipe;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::error::{MltoolsError, Result};
use profile::HardwareProfile;
use recipe::ModelRecipe;

const BUILTIN_PROFILES: &[(&str, &str)] = &[
    (
        "dgx-spark",
        include_str!("../../profiles/hardware/dgx-spark.yaml"),
    ),
    (
        "h100-80g",
        include_str!("../../profiles/hardware/h100-80g.yaml"),
    ),
    (
        "a100-80g",
        include_str!("../../profiles/hardware/a100-80g.yaml"),
    ),
    (
        "l40s-48g",
        include_str!("../../profiles/hardware/l40s-48g.yaml"),
    ),
    (
        "rtx-5090",
        include_str!("../../profiles/hardware/rtx-5090.yaml"),
    ),
    (
        "rtx-4090",
        include_str!("../../profiles/hardware/rtx-4090.yaml"),
    ),
    (
        "rtx-3090",
        include_str!("../../profiles/hardware/rtx-3090.yaml"),
    ),
    (
        "apple-m4-max-128g",
        include_str!("../../profiles/hardware/apple-m4-max-128g.yaml"),
    ),
    (
        "apple-m4-max-36g",
        include_str!("../../profiles/hardware/apple-m4-max-36g.yaml"),
    ),
    (
        "apple-m4-pro-48g",
        include_str!("../../profiles/hardware/apple-m4-pro-48g.yaml"),
    ),
    (
        "apple-m4-32g",
        include_str!("../../profiles/hardware/apple-m4-32g.yaml"),
    ),
    (
        "generic-cpu",
        include_str!("../../profiles/hardware/generic-cpu.yaml"),
    ),
];

const BUILTIN_RECIPES: &[(&str, &str)] = &[
    (
        "qwen2.5-72b-instruct",
        include_str!("../../profiles/recipes/qwen2.5-72b-instruct.yaml"),
    ),
    (
        "llama3.1-8b-instruct",
        include_str!("../../profiles/recipes/llama3.1-8b-instruct.yaml"),
    ),
];

/// Resolve the user's `~/.mltools` base directory.
pub fn mltools_home() -> PathBuf {
    if let Ok(custom) = std::env::var("MLTOOLS_HOME") {
        return PathBuf::from(custom);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".mltools")
}

/// Load all HardwareProfiles (built-in + `~/.mltools/profiles/hardware` + `./.mltools/profiles/hardware`).
pub fn load_profiles() -> Result<BTreeMap<String, HardwareProfile>> {
    let mut map = BTreeMap::new();

    for (name, yaml) in BUILTIN_PROFILES {
        let p: HardwareProfile =
            serde_yaml::from_str(yaml).map_err(|e| MltoolsError::InvalidConfig {
                path: format!("builtin:{name}"),
                message: e.to_string(),
            })?;
        map.insert(p.metadata.id.clone(), p);
    }

    let dirs_to_scan = [
        mltools_home().join("profiles").join("hardware"),
        PathBuf::from(".mltools").join("profiles").join("hardware"),
    ];

    for dir in dirs_to_scan {
        load_yaml_dir(&dir, |p: HardwareProfile| {
            map.insert(p.metadata.id.clone(), p);
        })?;
    }

    Ok(map)
}

/// Load all ModelRecipes (built-in + `~/.mltools/profiles/recipes` + `./.mltools/profiles/recipes`).
pub fn load_recipes() -> Result<BTreeMap<String, ModelRecipe>> {
    let mut map = BTreeMap::new();

    for (name, yaml) in BUILTIN_RECIPES {
        let r: ModelRecipe =
            serde_yaml::from_str(yaml).map_err(|e| MltoolsError::InvalidConfig {
                path: format!("builtin:{name}"),
                message: e.to_string(),
            })?;
        map.insert(r.metadata.id.clone(), r);
    }

    let dirs_to_scan = [
        mltools_home().join("profiles").join("recipes"),
        PathBuf::from(".mltools").join("profiles").join("recipes"),
    ];

    for dir in dirs_to_scan {
        load_yaml_dir(&dir, |r: ModelRecipe| {
            map.insert(r.metadata.id.clone(), r);
        })?;
    }

    Ok(map)
}

fn load_yaml_dir<T, F>(dir: &Path, mut on_item: F) -> Result<()>
where
    T: serde::de::DeserializeOwned,
    F: FnMut(T),
{
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("yaml" | "yml")
        ) {
            let content = std::fs::read_to_string(&path)?;
            let item: T =
                serde_yaml::from_str(&content).map_err(|e| MltoolsError::InvalidConfig {
                    path: path.display().to_string(),
                    message: e.to_string(),
                })?;
            on_item(item);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex::Regex;

    /// Every built-in profile must parse, carry a well-formed id, and be registered under
    /// that same id — a mismatch there would silently register the profile twice or lose it.
    #[test]
    fn test_builtin_profiles_are_well_formed() {
        let id_re = Regex::new(r"^[a-z0-9][a-z0-9-]*$").unwrap();
        let mut seen: Vec<String> = Vec::new();

        for (key, yaml) in BUILTIN_PROFILES {
            let p: HardwareProfile = serde_yaml::from_str(yaml)
                .map_err(|e| MltoolsError::InvalidConfig {
                    path: format!("builtin:{key}"),
                    message: e.to_string(),
                })
                .unwrap();

            assert!(
                id_re.is_match(&p.metadata.id),
                "profile '{key}' has invalid id '{}'",
                p.metadata.id
            );
            assert_eq!(
                &p.metadata.id, key,
                "profile registered as '{key}' but declares id '{}'",
                p.metadata.id
            );
            assert!(
                !seen.contains(&p.metadata.id),
                "duplicate profile id '{}'",
                p.metadata.id
            );
            seen.push(p.metadata.id.clone());
        }
    }
}
