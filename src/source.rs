use anyhow::{Context, Result, bail};
use chrono::Utc;
use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::Client;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

use crate::config::model::{ModelFormat, ModelMetadata, ModelSource};
use crate::metadata::{
    detect_format, extract_metadata, is_auxiliary_weight, is_model_shard, is_weight_file,
    resolve_model_path,
};
use crate::registry::{ModelRegistry, dir_size};

/// Parsed user source input for `mltools pull <source>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedSource {
    HuggingFace {
        repo_id: String,
        file: Option<String>,
    },
    Url(String),
    Local(PathBuf),
}

pub fn parse_source(input: &str) -> ParsedSource {
    if let Some(rest) = input.strip_prefix("hf://") {
        let parts: Vec<&str> = rest.splitn(3, '/').collect();
        if parts.len() >= 3 && !parts[2].is_empty() {
            return ParsedSource::HuggingFace {
                repo_id: format!("{}/{}", parts[0], parts[1]),
                file: Some(parts[2].to_string()),
            };
        }
        return ParsedSource::HuggingFace {
            repo_id: rest.trim_end_matches('/').to_string(),
            file: None,
        };
    }
    if input.starts_with("http://") || input.starts_with("https://") {
        return ParsedSource::Url(input.to_string());
    }
    if looks_like_hf_repo_id(input) {
        return ParsedSource::HuggingFace {
            repo_id: input.to_string(),
            file: None,
        };
    }
    ParsedSource::Local(PathBuf::from(input))
}

/// A bare `org/name` is the common way to refer to a Hugging Face repo, with no `hf://`
/// scheme in front of it. Treat it as one only when it is not also a path on disk and
/// carries no weight-file extension, so relative paths like `weights/my-model` and
/// `./qwen4.gguf` keep resolving as local paths.
fn looks_like_hf_repo_id(input: &str) -> bool {
    let mut parts = input.split('/');
    let (Some(first), Some(second), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let usable = |s: &str| !s.is_empty() && s != "." && s != ".." && !s.contains('\\');

    usable(first) && usable(second) && !Path::new(input).exists() && !is_weight_file(input)
}

/// Validate a user-supplied name (alias, profile ID, instance name) to prevent path traversal.
pub fn validate_safe_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.starts_with('.')
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
    {
        bail!(
            "Invalid name '{name}': must be non-empty and cannot contain '/', '\\', '..', or start with '.'"
        );
    }
    Ok(())
}

/// Safely join a relative path onto `base`, rejecting absolute paths and `..` components.
pub fn safe_join(base: &Path, rel: &str) -> Result<PathBuf> {
    use std::path::Component;
    let rel_path = Path::new(rel);
    let mut out = base.to_path_buf();
    let mut has_normal = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(part) => {
                out.push(part);
                has_normal = true;
            }
            Component::CurDir => {}
            _ => bail!("Unsafe path component in '{rel}'"),
        }
    }
    if !has_normal {
        bail!("Empty relative path '{rel}'");
    }
    Ok(out)
}

pub fn derive_alias(source: &ParsedSource, custom_name: Option<&str>) -> Result<String> {
    if let Some(n) = custom_name {
        validate_safe_name(n)?;
        return Ok(n.to_string());
    }
    let raw = match source {
        ParsedSource::HuggingFace { repo_id, file } => file
            .as_deref()
            .and_then(|f| Path::new(f).file_stem().and_then(|s| s.to_str()))
            .unwrap_or_else(|| repo_id.rsplit('/').next().unwrap_or(repo_id))
            .to_string(),
        ParsedSource::Url(url) => {
            let last = url
                .split('?')
                .next()
                .unwrap_or(url)
                .rsplit('/')
                .next()
                .unwrap_or("model");
            Path::new(last)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(last)
                .to_string()
        }
        ParsedSource::Local(path) => path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_string(),
    };
    let alias = sanitize_alias(&raw);
    validate_safe_name(&alias)?;
    Ok(alias)
}

fn sanitize_alias(raw: &str) -> String {
    raw.to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

/// Pull or register a model from HF, HTTP/HTTPS URL, or local path.
pub async fn pull_model(
    source_str: &str,
    custom_name: Option<&str>,
    symlink: bool,
    show_progress: bool,
) -> Result<ModelMetadata> {
    let parsed = parse_source(source_str);
    let alias = derive_alias(&parsed, custom_name)?;
    let models_dir = ModelRegistry::models_dir();
    std::fs::create_dir_all(&models_dir)?;

    let (local_path, model_source, sha256) = match &parsed {
        ParsedSource::Local(orig) => {
            if !orig.exists() {
                bail!("Local path does not exist: {}", orig.display());
            }
            let abs_orig = std::fs::canonicalize(orig)?;
            let file_name = abs_orig
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| alias.clone());
            let dest = safe_join(&models_dir.join(&alias), &file_name)?;
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent)?;
            }

            link_or_copy(&abs_orig, &dest, symlink)?;

            (
                dest,
                ModelSource::Local {
                    original_path: abs_orig,
                    symlink,
                },
                None,
            )
        }
        ParsedSource::Url(url) => {
            let file_name = url
                .split('?')
                .next()
                .unwrap_or(url)
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("model.bin");
            let dest = safe_join(&models_dir.join(&alias), file_name)?;
            let hash = download_file(url, &dest, None, show_progress).await?;
            (dest, ModelSource::Url { url: url.clone() }, Some(hash))
        }
        ParsedSource::HuggingFace { repo_id, file } => {
            if let Some(cached_path) = find_in_hf_cache(repo_id, file.as_deref()) {
                let leaf_name = cached_path
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| alias.clone());
                let dest = safe_join(&models_dir.join(&alias), &leaf_name)?;
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                link_or_copy(&cached_path, &dest, true)?;
                (
                    dest,
                    ModelSource::HuggingFace {
                        repo_id: repo_id.clone(),
                        file: file.clone(),
                        revision: Some("hf-cache".to_string()),
                    },
                    None,
                )
            } else {
                let hf_token = std::env::var("HF_TOKEN").ok();
                match file {
                    Some(file_name) => {
                        let dest = safe_join(&models_dir.join(&alias), file_name)?;
                        let url =
                            format!("https://huggingface.co/{repo_id}/resolve/main/{file_name}");
                        let hash =
                            download_file(&url, &dest, hf_token.as_deref(), show_progress).await?;
                        (
                            dest,
                            ModelSource::HuggingFace {
                                repo_id: repo_id.clone(),
                                file: Some(file_name.clone()),
                                revision: Some("main".to_string()),
                            },
                            Some(hash),
                        )
                    }
                    None => {
                        let repo_dir = models_dir.join(&alias);
                        download_hf_repo(repo_id, &repo_dir, hf_token.as_deref(), show_progress)
                            .await?;
                        (
                            repo_dir,
                            ModelSource::HuggingFace {
                                repo_id: repo_id.clone(),
                                file: None,
                                revision: Some("main".to_string()),
                            },
                            None,
                        )
                    }
                }
            }
        }
    };

    // A Hugging Face cache hit links the whole snapshot directory, and a local pull may
    // be given a directory too. Narrow a GGUF directory to its weight file so metadata
    // is read from the weights themselves and llama.cpp gets a path it can load.
    let local_path = resolve_model_path(&local_path, detect_format(&local_path))?;

    let extracted = extract_metadata(&local_path, &metadata_name_hint(&local_path, source_str))?;
    if extracted.unsafe_pickle_warning {
        eprintln!(
            "WARNING: '{}' uses legacy PyTorch pickle format (.bin/.pt), which can execute arbitrary code when loaded. Prefer GGUF or Safetensors.",
            local_path.display()
        );
    }
    let format = extracted.format.unwrap_or(ModelFormat::Gguf);

    let meta = ModelMetadata {
        name: alias,
        format,
        source: model_source,
        local_path,
        size_bytes: extracted.size_bytes,
        architecture: extracted.architecture,
        model_family: extracted.model_family,
        params_b: extracted.params_b,
        num_layers: extracted.num_layers,
        max_context_size: extracted.max_context_size,
        quantization: extracted.quantization,
        sha256,
        registered_at: Utc::now(),
        last_used_at: None,
    };

    let mut reg = ModelRegistry::load()?;
    reg.upsert(meta.clone());
    reg.save()?;

    Ok(meta)
}

/// Re-index a registered model whose recorded metadata no longer matches the disk.
///
/// Two things go stale in practice:
///
///  * `local_path` still pointing at a whole snapshot directory, registered before
///    directory resolution existed. Such an entry carries no architecture, layer count
///    or quantization, and runtimes that load one weight file fail on it outright.
///  * `size_bytes` captured while a Hugging Face download was still in flight. That
///    understates the model by orders of magnitude, and memory planning reads it.
///
/// Returns the metadata unchanged when there is nothing to correct.
pub fn reindex_model(meta: &ModelMetadata) -> Result<ModelMetadata> {
    if !meta.local_path.is_dir() {
        return Ok(meta.clone());
    }
    let file = resolve_model_path(&meta.local_path, Some(meta.format))?;

    // Re-measuring is one directory walk over a handful of entries, and it is the only
    // way to notice a size recorded mid-download.
    let on_disk = dir_size(&file);
    if file == meta.local_path && on_disk == meta.size_bytes {
        return Ok(meta.clone());
    }

    let extracted = extract_metadata(&file, &metadata_name_hint(&file, &meta.name))?;

    let mut updated = meta.clone();
    updated.local_path = file;
    updated.size_bytes = on_disk;
    updated.format = extracted.format.unwrap_or(updated.format);
    updated.architecture = extracted.architecture.or(updated.architecture);
    updated.model_family = extracted.model_family.or(updated.model_family);
    updated.params_b = extracted.params_b.or(updated.params_b);
    updated.num_layers = extracted.num_layers.or(updated.num_layers);
    updated.max_context_size = extracted.max_context_size.or(updated.max_context_size);
    updated.quantization = extracted.quantization.or(updated.quantization);
    Ok(updated)
}

/// Best string to infer parameter count and quantization from: the weight file's own
/// name when we have one (`Qwen3.5-4B-Q4_K_M.gguf` names both), else the caller's hint.
fn metadata_name_hint(path: &Path, fallback: &str) -> String {
    if path.is_file() {
        return path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| fallback.to_string());
    }
    fallback.to_string()
}

async fn download_file(
    url: &str,
    dest: &Path,
    bearer_token: Option<&str>,
    show_progress: bool,
) -> Result<String> {
    let tmp_dir = ModelRegistry::tmp_dir();
    std::fs::create_dir_all(&tmp_dir)?;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let url_hash = format!("{:x}", Sha256::digest(url.as_bytes()));
    let part_name = format!(
        "{}-{}.part",
        &url_hash[..12],
        dest.file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "download".into())
    );
    let part_path = tmp_dir.join(part_name);

    let mut existing_len = if part_path.exists() {
        std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };

    let client = Client::builder().user_agent("mltools/0.1").build()?;
    let send_request = |range_start: u64| {
        let mut req = client.get(url);
        if let Some(tok) = bearer_token {
            req = req.bearer_auth(tok);
        }
        if range_start > 0 {
            req = req.header("Range", format!("bytes={range_start}-"));
        }
        req.send()
    };

    let mut resp = send_request(existing_len)
        .await
        .with_context(|| format!("Failed to request {url}"))?;
    if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        let _ = std::fs::remove_file(&part_path);
        existing_len = 0;
        resp = send_request(0)
            .await
            .with_context(|| format!("Failed to retry {url} without Range"))?;
    }

    let is_resumed = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    if !resp.status().is_success() && !is_resumed {
        bail!("HTTP {} while downloading {}", resp.status(), url);
    }

    let start_offset = if is_resumed { existing_len } else { 0 };
    let total_size = resp
        .content_length()
        .map(|len| len + start_offset)
        .unwrap_or(0);

    let pb = if show_progress {
        let bar = if total_size > 0 {
            ProgressBar::new(total_size)
        } else {
            ProgressBar::new_spinner()
        };
        bar.set_draw_target(indicatif::ProgressDrawTarget::stderr_with_hz(10));
        let display_name = dest
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "model".into());
        bar.set_style(
            ProgressStyle::with_template(
                "│  {spinner:.cyan} Pulling   {msg} [{bar:24.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
            )
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"])
            .progress_chars("█▓░"),
        );
        bar.set_message(display_name);
        if start_offset > 0 {
            bar.set_position(start_offset);
        }
        bar
    } else {
        ProgressBar::hidden()
    };

    let mut file = if is_resumed {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&part_path)
            .await?
    } else {
        tokio::fs::File::create(&part_path).await?
    };

    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let data = chunk?;
        file.write_all(&data).await?;
        pb.inc(data.len() as u64);
    }
    file.flush().await?;
    pb.finish_and_clear();

    if std::fs::rename(&part_path, dest).is_err() {
        std::fs::copy(&part_path, dest)?;
        let _ = std::fs::remove_file(&part_path);
    }
    let hash_hex = compute_sha256(dest)?;
    Ok(hash_hex)
}

fn compute_sha256(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[derive(serde::Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
}

fn should_download_hf_file(path: &str) -> bool {
    let lower = path.to_lowercase();
    lower.ends_with(".safetensors")
        || lower.ends_with(".json")
        || lower.ends_with(".model")
        || lower.ends_with(".tiktoken")
        || lower.ends_with(".txt")
        || lower.ends_with(".gguf")
}

async fn download_hf_repo(
    repo_id: &str,
    dest_dir: &Path,
    bearer_token: Option<&str>,
    show_progress: bool,
) -> Result<()> {
    let tree_url = format!("https://huggingface.co/api/models/{repo_id}/tree/main");
    let client = Client::builder().user_agent("mltools/0.1").build()?;
    let mut req = client.get(&tree_url);
    if let Some(tok) = bearer_token {
        req = req.bearer_auth(tok);
    }

    let resp = req
        .send()
        .await
        .with_context(|| format!("Failed to list Hugging Face repo {repo_id}"))?;
    if !resp.status().is_success() {
        bail!(
            "HTTP {} while listing Hugging Face repo {repo_id}",
            resp.status()
        );
    }

    let entries: Vec<HfTreeEntry> = resp.json().await?;
    let files: Vec<String> = entries
        .into_iter()
        .filter(|e| e.entry_type == "file" && should_download_hf_file(&e.path))
        .map(|e| e.path)
        .collect();

    if files.is_empty() {
        bail!("No downloadable model files found in hf://{repo_id}");
    }

    // Repos that ship several quantizations hold one weight file per quant. Downloading
    // all of them is never what a caller who named the repo meant, and it can be tens of
    // gigabytes, so stop and ask for the file instead. Shards of one split model are the
    // exception: those really do belong together.
    let weights: Vec<&String> = files
        .iter()
        .filter(|f| is_weight_file(f))
        .filter(|f| {
            !is_auxiliary_weight(
                Path::new(f)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(""),
            )
        })
        .collect();
    if weights.len() > 1 && !weights.iter().all(|f| is_model_shard(f)) {
        let mut list: Vec<String> = weights.iter().map(|f| format!("'{f}'")).collect();
        list.sort();
        bail!(
            "Hugging Face repo '{repo_id}' holds {} model files: {}. Pull the one you want: `mltools pull hf://{repo_id}/<file>`.",
            weights.len(),
            list.join(", ")
        );
    }

    std::fs::create_dir_all(dest_dir)?;
    for file_path in files {
        let target = safe_join(dest_dir, &file_path)?;
        let url = format!("https://huggingface.co/{repo_id}/resolve/main/{file_path}");
        download_file(&url, &target, bearer_token, show_progress).await?;
    }

    Ok(())
}

/// Resolve the local Hugging Face hub cache directory (`HF_HUB_CACHE` > `HF_HOME/hub` > `~/.cache/huggingface/hub`).
pub fn hf_cache_hub_dir() -> PathBuf {
    if let Ok(hub) = std::env::var("HF_HUB_CACHE") {
        return PathBuf::from(hub);
    }
    if let Ok(home) = std::env::var("HF_HOME") {
        return PathBuf::from(home).join("hub");
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("huggingface")
        .join("hub")
}

/// Look up a repo or specific file in the default local Hugging Face cache.
pub fn find_in_hf_cache(repo_id: &str, file: Option<&str>) -> Option<PathBuf> {
    find_in_hf_cache_in(&hf_cache_hub_dir(), repo_id, file)
}

/// Look up a repo or specific file in a given Hugging Face hub cache directory.
pub fn find_in_hf_cache_in(hub_dir: &Path, repo_id: &str, file: Option<&str>) -> Option<PathBuf> {
    let repo_folder = format!("models--{}", repo_id.replace('/', "--"));
    let repo_dir = hub_dir.join(repo_folder);
    if !repo_dir.is_dir() {
        return None;
    }

    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    // Prefer the commit hash recorded in refs/main; otherwise pick the first snapshot directory.
    let snapshot_dir = repo_dir
        .join("refs")
        .join("main")
        .exists()
        .then(|| std::fs::read_to_string(repo_dir.join("refs").join("main")).ok())
        .flatten()
        .map(|hash| snapshots_dir.join(hash.trim()))
        .filter(|p| p.is_dir())
        .or_else(|| {
            std::fs::read_dir(&snapshots_dir)
                .ok()?
                .flatten()
                .map(|e| e.path())
                .find(|p| p.is_dir())
        })?;

    match file {
        Some(f) => {
            let candidate = safe_join(&snapshot_dir, f).ok()?;
            candidate.exists().then_some(candidate)
        }
        None => Some(snapshot_dir),
    }
}

fn link_or_copy(src: &Path, dst: &Path, symlink: bool) -> Result<()> {
    if symlink {
        #[cfg(unix)]
        {
            if dst.exists() || dst.is_symlink() {
                let _ = std::fs::remove_file(dst);
            }
            std::os::unix::fs::symlink(src, dst)?;
            return Ok(());
        }
    }
    copy_path(src, dst)
}

fn copy_path(src: &Path, dst: &Path) -> Result<()> {
    if src.is_file() {
        std::fs::copy(src, dst)?;
        return Ok(());
    }
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let target = dst.join(entry.file_name());
        copy_path(&entry.path(), &target)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_parse_source_variants() {
        assert_eq!(
            parse_source("hf://Qwen/Qwen2.5-7B-Instruct-GGUF/qwen.gguf"),
            ParsedSource::HuggingFace {
                repo_id: "Qwen/Qwen2.5-7B-Instruct-GGUF".into(),
                file: Some("qwen.gguf".into()),
            }
        );
        assert_eq!(
            parse_source("hf://meta-llama/Llama-3.1-8B-Instruct"),
            ParsedSource::HuggingFace {
                repo_id: "meta-llama/Llama-3.1-8B-Instruct".into(),
                file: None,
            }
        );
        assert_eq!(
            parse_source("https://example.com/model.gguf"),
            ParsedSource::Url("https://example.com/model.gguf".into())
        );
        assert_eq!(
            parse_source("/tmp/local.gguf"),
            ParsedSource::Local(PathBuf::from("/tmp/local.gguf"))
        );
    }

    /// `mltools run unsloth/Qwen3.5-4B-GGUF` is how people actually type a model name;
    /// without the bare-repo form it resolves as a local path and fails.
    #[test]
    fn test_parse_source_bare_hf_repo_id() {
        assert_eq!(
            parse_source("unsloth/Qwen3.5-4B-GGUF"),
            ParsedSource::HuggingFace {
                repo_id: "unsloth/Qwen3.5-4B-GGUF".into(),
                file: None,
            }
        );
        assert_eq!(
            parse_source("meta-llama/Llama-3.1-8B-Instruct"),
            ParsedSource::HuggingFace {
                repo_id: "meta-llama/Llama-3.1-8B-Instruct".into(),
                file: None,
            }
        );
    }

    /// The bare form must not steal relative paths: anything on disk, and anything that
    /// names a weight file, stays local.
    #[test]
    fn test_parse_source_keeps_local_paths_local() {
        let tmp = TempDir::new().unwrap();
        let existing = tmp.path().join("weights");
        std::fs::create_dir(&existing).unwrap();

        // An existing directory with an `org/name` shape is a local path.
        assert_eq!(
            parse_source(existing.to_str().unwrap()),
            ParsedSource::Local(existing.clone())
        );

        // A weight file extension marks a local path even when it is not on disk yet.
        assert_eq!(
            parse_source("weights/qwen4.gguf"),
            ParsedSource::Local(PathBuf::from("weights/qwen4.gguf"))
        );

        // Deeper paths and dot-relative paths are never repo ids.
        assert_eq!(
            parse_source("./a/b/c"),
            ParsedSource::Local(PathBuf::from("./a/b/c"))
        );
    }

    #[test]
    fn test_find_in_hf_cache() {
        let tmp = TempDir::new().unwrap();
        let repo_dir = tmp.path().join("models--Qwen--Qwen2.5-7B-Instruct");
        let snap_dir = repo_dir.join("snapshots").join("deadbeef");
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::create_dir_all(&snap_dir).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), "deadbeef\n").unwrap();
        std::fs::write(snap_dir.join("qwen.gguf"), b"GGUF").unwrap();

        let found_dir = find_in_hf_cache_in(tmp.path(), "Qwen/Qwen2.5-7B-Instruct", None);
        assert_eq!(found_dir, Some(snap_dir.clone()));

        let found_file =
            find_in_hf_cache_in(tmp.path(), "Qwen/Qwen2.5-7B-Instruct", Some("qwen.gguf"));
        assert_eq!(found_file, Some(snap_dir.join("qwen.gguf")));

        let missing =
            find_in_hf_cache_in(tmp.path(), "Qwen/Qwen2.5-7B-Instruct", Some("nope.gguf"));
        assert_eq!(missing, None);
    }
}
