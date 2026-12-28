use regex::Regex;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::config::model::ModelFormat;
use crate::error::Result;
use crate::registry::dir_size;

#[derive(Debug, Clone, Default)]
pub struct ExtractedMetadata {
    pub format: Option<ModelFormat>,
    pub size_bytes: u64,
    pub architecture: Option<String>,
    pub model_family: Option<String>,
    pub params_b: Option<f64>,
    pub num_layers: Option<u32>,
    pub max_context_size: Option<u32>,
    pub quantization: Option<String>,
    pub unsafe_pickle_warning: bool,
}

/// Detect model format from file extension, magic bytes, or directory contents.
pub fn detect_format(path: &Path) -> Option<ModelFormat> {
    if path.is_dir() {
        if let Ok(entries) = std::fs::read_dir(path) {
            let mut has_safetensors = false;
            let mut has_gguf = false;
            let mut has_bin = false;
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
                    match ext.to_lowercase().as_str() {
                        "safetensors" => has_safetensors = true,
                        "gguf" => has_gguf = true,
                        "bin" | "pt" => has_bin = true,
                        _ => {}
                    }
                }
            }
            if has_safetensors {
                return Some(ModelFormat::Safetensors);
            }
            if has_gguf {
                return Some(ModelFormat::Gguf);
            }
            if has_bin {
                return Some(ModelFormat::Pytorch);
            }
        }
        return None;
    }

    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        match ext.to_lowercase().as_str() {
            "gguf" => return Some(ModelFormat::Gguf),
            "safetensors" => return Some(ModelFormat::Safetensors),
            "onnx" => return Some(ModelFormat::Onnx),
            "bin" | "pt" | "pth" => return Some(ModelFormat::Pytorch),
            _ => {}
        }
    }

    // Fallback: inspect magic bytes for GGUF
    if let Ok(mut f) = File::open(path) {
        let mut magic = [0u8; 4];
        if f.read_exact(&mut magic).is_ok() && &magic == b"GGUF" {
            return Some(ModelFormat::Gguf);
        }
    }

    None
}

/// Extract model metadata from a GGUF file, Safetensors directory/file, or filename hints.
pub fn extract_metadata(path: &Path, name_hint: &str) -> Result<ExtractedMetadata> {
    let format = detect_format(path);
    let size_bytes = dir_size(path);
    let mut meta = ExtractedMetadata {
        format,
        size_bytes,
        unsafe_pickle_warning: format == Some(ModelFormat::Pytorch),
        ..Default::default()
    };

    match format {
        Some(ModelFormat::Gguf) if path.is_file() => {
            let _ = parse_gguf_header(path, &mut meta);
        }
        Some(ModelFormat::Safetensors) => {
            let config_path = if path.is_dir() {
                path.join("config.json")
            } else {
                path.parent()
                    .map(|p| p.join("config.json"))
                    .unwrap_or_default()
            };
            if config_path.exists() {
                let _ = parse_hf_config_json(&config_path, &mut meta);
            }
        }
        _ => {}
    }

    if meta.params_b.is_none() {
        meta.params_b = infer_params_b(name_hint);
    }
    if meta.quantization.is_none() {
        meta.quantization = infer_quantization(name_hint);
    }

    Ok(meta)
}

fn parse_hf_config_json(path: &Path, meta: &mut ExtractedMetadata) -> Result<()> {
    let content = std::fs::read_to_string(path)?;
    let v: serde_json::Value = serde_json::from_str(&content)?;
    if let Some(arch) = v.get("model_type").and_then(|x| x.as_str()) {
        meta.architecture = Some(arch.to_string());
    }
    if let Some(layers) = v.get("num_hidden_layers").and_then(|x| x.as_u64()) {
        meta.num_layers = Some(layers as u32);
    }
    if let Some(ctx) = v.get("max_position_embeddings").and_then(|x| x.as_u64()) {
        meta.max_context_size = Some(ctx as u32);
    }
    Ok(())
}

/// Minimal GGUF v2/v3 header parser to extract architecture, layers, and context length.
fn parse_gguf_header(path: &Path, meta: &mut ExtractedMetadata) -> std::io::Result<()> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Ok(());
    }

    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return Ok(());
    }

    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    // Cap KV scan to avoid spending time on malformed files.
    let limit = kv_count.min(512);
    for _ in 0..limit {
        let key = read_gguf_string(&mut r)?;
        let val_type = read_u32(&mut r)?;
        match val_type {
            // UINT32
            4 => {
                let v = read_u32(&mut r)?;
                if key.ends_with(".block_count") {
                    meta.num_layers = Some(v);
                } else if key.ends_with(".context_length") {
                    meta.max_context_size = Some(v);
                }
            }
            // STRING
            8 => {
                let s = read_gguf_string(&mut r)?;
                if key == "general.architecture" {
                    meta.architecture = Some(s);
                } else if key == "general.name" && meta.model_family.is_none() {
                    meta.model_family = Some(s);
                }
            }
            // UINT64
            10 => {
                let v = read_u64(&mut r)?;
                if key.ends_with(".block_count") {
                    meta.num_layers = u32::try_from(v).ok();
                } else if key.ends_with(".context_length") {
                    meta.max_context_size = u32::try_from(v).ok();
                }
            }
            // Skip other scalar/array types safely
            other => {
                if !skip_gguf_value(&mut r, other)? {
                    break;
                }
            }
        }
    }

    Ok(())
}

fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_gguf_string(r: &mut impl Read) -> std::io::Result<String> {
    let len = read_u64(r)? as usize;
    if len > 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "gguf string too large",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

fn skip_bytes(r: &mut impl Read, n: usize) -> std::io::Result<()> {
    let mut remaining = n;
    let mut buf = [0u8; 1024];
    while remaining > 0 {
        let to_read = remaining.min(buf.len());
        r.read_exact(&mut buf[..to_read])?;
        remaining -= to_read;
    }
    Ok(())
}

fn skip_gguf_value(r: &mut impl Read, val_type: u32) -> std::io::Result<bool> {
    match val_type {
        0 | 1 | 7 => skip_bytes(r, 1)?, // u8, i8, bool
        2 | 3 => skip_bytes(r, 2)?,     // u16, i16
        4..=6 => skip_bytes(r, 4)?,     // u32, i32, f32
        8 => {
            let _ = read_gguf_string(r)?;
        }
        9 => {
            // Array: elem_type (u32) + count (u64)
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            if count > 2_000_000 {
                return Ok(false);
            }
            for _ in 0..count {
                if !skip_gguf_value(r, elem_type)? {
                    return Ok(false);
                }
            }
        }
        10..=12 => skip_bytes(r, 8)?, // u64, i64, f64
        _ => return Ok(false),
    }
    Ok(true)
}

fn infer_params_b(name: &str) -> Option<f64> {
    let re = Regex::new(r"(?i)(\d+(?:\.\d+)?)b\b").ok()?;
    let caps = re.captures(name)?;
    caps.get(1)?.as_str().parse::<f64>().ok()
}

fn infer_quantization(name: &str) -> Option<String> {
    let re = Regex::new(r"(?i)\b(Q[2-8]_[01K](?:_[SML])?|F16|BF16|FP8|NVFP4|AWQ|GPTQ)\b").ok()?;
    let caps = re.captures(name)?;
    Some(caps.get(1)?.as_str().to_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn test_parse_gguf_header() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("qwen2.5-7b-q4_k_m.gguf");

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        buf.extend_from_slice(&3u64.to_le_bytes()); // kv count

        // KV 1: general.architecture = "qwen2"
        write_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(&mut buf, "qwen2");

        // KV 2: qwen2.block_count = 28
        write_gguf_str(&mut buf, "qwen2.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&28u32.to_le_bytes());

        // KV 3: qwen2.context_length = 32768
        write_gguf_str(&mut buf, "qwen2.context_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&32768u32.to_le_bytes());

        let mut f = File::create(&path).unwrap();
        f.write_all(&buf).unwrap();

        let meta = extract_metadata(&path, "qwen2.5-7b-q4_k_m.gguf").unwrap();
        assert_eq!(meta.format, Some(ModelFormat::Gguf));
        assert_eq!(meta.architecture.as_deref(), Some("qwen2"));
        assert_eq!(meta.num_layers, Some(28));
        assert_eq!(meta.max_context_size, Some(32768));
        assert_eq!(meta.params_b, Some(7.0));
        assert_eq!(meta.quantization.as_deref(), Some("Q4_K_M"));
    }

    #[test]
    fn test_parse_safetensors_dir() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("model.safetensors"), b"weights").unwrap();
        std::fs::write(
            tmp.path().join("config.json"),
            r#"{"model_type": "llama", "num_hidden_layers": 32, "max_position_embeddings": 131072}"#,
        )
        .unwrap();

        let meta = extract_metadata(tmp.path(), "Llama-3.1-8B-Instruct").unwrap();
        assert_eq!(meta.format, Some(ModelFormat::Safetensors));
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.num_layers, Some(32));
        assert_eq!(meta.max_context_size, Some(131072));
        assert_eq!(meta.params_b, Some(8.0));
    }
}
