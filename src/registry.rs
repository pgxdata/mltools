use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::config::mltools_home;
use crate::config::model::{ModelMetadata, ModelSource};
use crate::error::{MltoolsError, Result};

/// Local model registry persisted at `~/.mltools/models/registry.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelRegistry {
    pub models: BTreeMap<String, ModelMetadata>,
}

impl ModelRegistry {
    pub fn models_dir() -> PathBuf {
        mltools_home().join("models")
    }

    pub fn registry_path() -> PathBuf {
        Self::models_dir().join("registry.json")
    }

    pub fn tmp_dir() -> PathBuf {
        mltools_home().join("tmp")
    }

    pub fn load() -> Result<Self> {
        Self::load_from(&Self::registry_path())
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = std::fs::read_to_string(path)?;
        let reg: Self = serde_json::from_str(&content)?;
        Ok(reg)
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&Self::registry_path())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn upsert(&mut self, meta: ModelMetadata) {
        self.models.insert(meta.name.clone(), meta);
    }

    pub fn get(&self, name: &str) -> Option<&ModelMetadata> {
        self.models.get(name)
    }

    pub fn list(&self) -> Vec<&ModelMetadata> {
        self.models.values().collect()
    }

    /// Remove a model from the registry and delete managed local files (preserving originals for symlinks).
    pub fn remove(&mut self, name: &str) -> Result<ModelMetadata> {
        let meta = self
            .models
            .remove(name)
            .ok_or_else(|| MltoolsError::ModelNotFound(name.to_string()))?;

        let is_symlink_source = matches!(meta.source, ModelSource::Local { symlink: true, .. });

        if meta.local_path.exists() || meta.local_path.is_symlink() {
            if is_symlink_source || meta.local_path.is_symlink() {
                let _ = std::fs::remove_file(&meta.local_path);
            } else if meta.local_path.is_dir() {
                let _ = std::fs::remove_dir_all(&meta.local_path);
            } else {
                let _ = std::fs::remove_file(&meta.local_path);
            }
        }
        // Clean up empty parent alias directory if it's inside models_dir.
        if let Some(parent) = meta.local_path.parent()
            && parent != Self::models_dir()
        {
            let _ = std::fs::remove_dir(parent);
        }

        Ok(meta)
    }

    /// Clean up interrupted downloads in `~/.mltools/tmp` and return bytes freed.
    pub fn prune_tmp() -> Result<u64> {
        let dir = Self::tmp_dir();
        if !dir.exists() {
            return Ok(0);
        }
        let freed = dir_size(&dir);
        std::fs::remove_dir_all(&dir)?;
        Ok(freed)
    }
}

pub fn dir_size(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.file_type().is_symlink() {
        // For top-level symlinked model files, report target size without recursing symlink cycles.
        return std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    }
    if meta.is_file() {
        return meta.len();
    }
    let mut total = 0;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Ok(em) = std::fs::symlink_metadata(&p) {
                if em.file_type().is_symlink() {
                    continue;
                }
                if em.is_dir() {
                    total += dir_size(&p);
                } else {
                    total += em.len();
                }
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::model::ModelFormat;
    use chrono::Utc;
    use tempfile::TempDir;

    #[test]
    fn test_registry_upsert_save_load_remove() {
        let tmp = TempDir::new().unwrap();
        let reg_path = tmp.path().join("registry.json");
        let model_file = tmp.path().join("demo.gguf");
        std::fs::write(&model_file, b"dummy").unwrap();

        let mut reg = ModelRegistry::default();
        reg.upsert(ModelMetadata {
            name: "demo".into(),
            format: ModelFormat::Gguf,
            source: ModelSource::Url {
                url: "https://example.com/demo.gguf".into(),
            },
            local_path: model_file.clone(),
            size_bytes: 5,
            architecture: Some("llama".into()),
            model_family: None,
            params_b: Some(7.0),
            num_layers: Some(32),
            max_context_size: Some(8192),
            quantization: Some("Q4_K_M".into()),
            sha256: None,
            registered_at: Utc::now(),
            last_used_at: None,
        });
        reg.save_to(&reg_path).unwrap();

        let mut loaded = ModelRegistry::load_from(&reg_path).unwrap();
        assert_eq!(loaded.list().len(), 1);
        assert!(loaded.get("demo").is_some());

        loaded.remove("demo").unwrap();
        assert!(loaded.list().is_empty());
        assert!(!model_file.exists());
    }
}
