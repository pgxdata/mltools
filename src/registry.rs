use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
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

    /// Find a registered model by any name the caller is likely to have at hand: the
    /// exact alias, or the Hugging Face repo id recorded in its source — with or without
    /// the `org/` prefix, and regardless of casing.
    ///
    /// `mltools run unsloth/Qwen3.5-4B-GGUF` should find the model registered as
    /// `qwen3.5-4b-gguf`. The alias is derived from the repo id at pull time, but the
    /// casing and the `org/` prefix are not something a caller should have to remember.
    pub fn get_flexible(&self, name: &str) -> Option<&ModelMetadata> {
        if let Some(m) = self.models.get(name) {
            return Some(m);
        }
        self.models.values().find(|m| {
            m.name.eq_ignore_ascii_case(name)
                || matches!(
                    &m.source,
                    ModelSource::HuggingFace { repo_id, .. }
                        if repo_id.eq_ignore_ascii_case(name)
                            || repo_id.rsplit('/').next().is_some_and(|leaf| leaf.eq_ignore_ascii_case(name))
                )
        })
    }

    /// Remove by any name [`get_flexible`] accepts.
    pub fn remove_flexible(&mut self, name: &str) -> Result<ModelMetadata> {
        let key = self
            .get_flexible(name)
            .map(|m| m.name.clone())
            .ok_or_else(|| MltoolsError::ModelNotFound(name.to_string()))?;
        self.remove(&key)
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

/// Total size in bytes of a file or of a directory tree.
///
/// Symlinks are followed, because both shapes a registered model can take rely on it:
/// a symlinked model file reports its target's size, and a symlinked directory — the
/// layout produced by Hugging Face cache pulls, where the registered path links to a
/// snapshot directory whose own files link into the shared `blobs/` store — is measured
/// by its contents.
pub fn dir_size(path: &Path) -> u64 {
    let mut visited = HashSet::new();
    dir_size_following(path, &mut visited)
}

/// Walk `path` following symlinks and sum every reachable byte.
///
/// Each directory is entered at most once (`visited` holds canonicalized paths), so a
/// symlink cycle terminates instead of recursing forever. Symlinked *files* are followed
/// rather than skipped: skipping them would under-report HF cache snapshots to zero.
fn dir_size_following(path: &Path, visited: &mut HashSet<PathBuf>) -> u64 {
    // symlink_metadata does not follow links, so a dangling symlink stays distinguishable
    // from a live one and cannot be mistaken for a zero-byte file.
    let Ok(self_meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };

    let meta = if self_meta.file_type().is_symlink() {
        match std::fs::metadata(path) {
            Ok(target) => target,
            Err(_) => return 0,
        }
    } else {
        self_meta
    };

    if meta.is_file() {
        return meta.len();
    }
    if !meta.is_dir() {
        return 0;
    }

    let Ok(real) = std::fs::canonicalize(path) else {
        return 0;
    };
    if !visited.insert(real) {
        return 0;
    }

    let mut total = 0;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            total += dir_size_following(&entry.path(), visited);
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

    /// Every name a caller has at hand for the same model must resolve to one entry.
    #[test]
    fn test_get_flexible_matches_alias_and_repo_id() {
        let tmp = TempDir::new().unwrap();
        let mut reg = ModelRegistry::default();
        reg.upsert(ModelMetadata {
            name: "qwen3.5-4b-gguf".into(),
            format: ModelFormat::Gguf,
            source: ModelSource::HuggingFace {
                repo_id: "unsloth/Qwen3.5-4B-GGUF".into(),
                file: None,
                revision: Some("hf-cache".into()),
            },
            local_path: tmp.path().join("Qwen3.5-4B-Q4_K_M.gguf"),
            size_bytes: 10,
            architecture: None,
            model_family: None,
            params_b: None,
            num_layers: None,
            max_context_size: None,
            quantization: None,
            sha256: None,
            registered_at: Utc::now(),
            last_used_at: None,
        });

        for name in [
            "qwen3.5-4b-gguf",
            "unsloth/Qwen3.5-4B-GGUF",
            "Qwen3.5-4B-GGUF",
            "unsloth/qwen3.5-4b-gguf",
        ] {
            assert_eq!(
                reg.get_flexible(name).map(|m| m.name.as_str()),
                Some("qwen3.5-4b-gguf"),
                "failed to resolve '{name}'"
            );
        }
        assert!(reg.get_flexible("someone/other-model").is_none());
    }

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

    #[cfg(unix)]
    #[test]
    fn test_dir_size_symlinked_file_reports_target_size() {
        let tmp = TempDir::new().unwrap();
        let real = tmp.path().join("model.gguf");
        std::fs::write(&real, vec![0u8; 1234]).unwrap();

        let link = tmp.path().join("registered.gguf");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        assert_eq!(dir_size(&link), 1234);
    }

    /// A Hugging Face cache pull registers a symlink to a snapshot directory, and the
    /// snapshot's own files are symlinks into the shared `blobs/` store. Measuring that
    /// path must yield the real weight size, not the directory inode size.
    #[cfg(unix)]
    #[test]
    fn test_dir_size_hf_cache_snapshot_layout() {
        let tmp = TempDir::new().unwrap();

        let blobs = tmp.path().join("blobs");
        std::fs::create_dir(&blobs).unwrap();
        let blob = blobs.join("sha256deadbeef");
        std::fs::write(&blob, vec![0u8; 2048]).unwrap();

        let snapshot = tmp.path().join("snapshots").join("c0ffee");
        std::fs::create_dir_all(&snapshot).unwrap();
        std::os::unix::fs::symlink(&blob, snapshot.join("model.safetensors")).unwrap();
        std::fs::write(snapshot.join("config.json"), b"{}").unwrap();

        let registered = tmp.path().join("models").join("qwen").join("c0ffee");
        std::fs::create_dir_all(registered.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&snapshot, &registered).unwrap();

        // 2048 (blob behind the snapshot's file link) + 2 (config.json)
        assert_eq!(dir_size(&registered), 2050);
    }

    /// Symlinks pointing back at an ancestor must terminate rather than loop forever.
    #[cfg(unix)]
    #[test]
    fn test_dir_size_symlink_cycle_terminates() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("root");
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("weights"), vec![0u8; 10]).unwrap();

        std::os::unix::fs::symlink(&root, root.join("self")).unwrap();
        std::os::unix::fs::symlink(tmp.path(), root.join("up")).unwrap();

        assert_eq!(dir_size(&root), 10);
    }

    #[test]
    fn test_dir_size_missing_path_is_zero() {
        let tmp = TempDir::new().unwrap();
        assert_eq!(dir_size(&tmp.path().join("nope")), 0);

        #[cfg(unix)]
        {
            let dangling = tmp.path().join("dangling");
            std::os::unix::fs::symlink(tmp.path().join("gone"), &dangling).unwrap();
            assert_eq!(dir_size(&dangling), 0);
        }
    }
}
