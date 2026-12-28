use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;

use crate::config::mltools_home;
use crate::config::profile::{HardwareProfile, RuntimeKind};
use crate::error::Result;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DetectedGpu {
    pub vendor: String,
    pub name: String,
    pub vram_gb: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstalledRuntime {
    pub kind: RuntimeKind,
    pub binary_path: PathBuf,
    #[serde(default)]
    pub version: Option<String>,
}

/// Cached host environment config (`~/.mltools/env.json`), updated via `mltools env refresh`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedEnvironment {
    pub detected_at: DateTime<Utc>,
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub gpus: Vec<DetectedGpu>,
    pub active_profile_id: String,
    pub installed_runtimes: BTreeMap<RuntimeKind, InstalledRuntime>,
}

impl CachedEnvironment {
    pub fn cache_path() -> PathBuf {
        mltools_home().join("env.json")
    }

    /// Load cached environment if present; otherwise probe once and save.
    pub fn load_or_detect(profiles: &BTreeMap<String, HardwareProfile>) -> Result<Self> {
        let path = Self::cache_path();
        if path.exists() {
            let content = std::fs::read_to_string(&path)?;
            if let Ok(env) = serde_json::from_str::<Self>(&content) {
                return Ok(env);
            }
        }
        Self::refresh(profiles)
    }

    /// Re-probe host hardware and installed runtimes, then persist to `~/.mltools/env.json`.
    pub fn refresh(profiles: &BTreeMap<String, HardwareProfile>) -> Result<Self> {
        let gpus = detect_gpus();
        let installed_runtimes = detect_installed_runtimes();
        let active_profile_id = match_profile(&gpus, profiles);

        let env = Self {
            detected_at: Utc::now(),
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_cores: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            gpus,
            active_profile_id,
            installed_runtimes,
        };

        env.save()?;
        Ok(env)
    }

    /// Persist this environment snapshot to `~/.mltools/env.json`.
    pub fn save(&self) -> Result<()> {
        let path = Self::cache_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

fn detect_gpus() -> Vec<DetectedGpu> {
    // Probe NVIDIA GPUs via nvidia-smi if available.
    if let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        && output.status.success()
    {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut gpus = Vec::new();
        for line in stdout.lines() {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if let Some(name) = parts.first().filter(|s| !s.is_empty()) {
                let vram_gb = parts
                    .get(1)
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(|mb| (mb / 1024.0 * 10.0).round() / 10.0);
                gpus.push(DetectedGpu {
                    vendor: "nvidia".to_string(),
                    name: (*name).to_string(),
                    vram_gb,
                });
            }
        }
        if !gpus.is_empty() {
            return gpus;
        }
    }
    Vec::new()
}

fn detect_installed_runtimes() -> BTreeMap<RuntimeKind, InstalledRuntime> {
    let candidates: &[(RuntimeKind, &str)] = &[
        (RuntimeKind::LlamaCpp, "llama-server"),
        (RuntimeKind::Ollama, "ollama"),
        (RuntimeKind::Vllm, "vllm"),
        (RuntimeKind::Trtllm, "trtllm-serve"),
        (RuntimeKind::MlxLm, "mlx_lm.server"),
    ];

    let mut found = BTreeMap::new();
    for &(kind, bin) in candidates {
        if let Ok(path) = which::which(bin) {
            let version = probe_version(&path);
            found.insert(
                kind,
                InstalledRuntime {
                    kind,
                    binary_path: path,
                    version,
                },
            );
        }
    }

    // Check SGLang via python3 -c "import sglang" if python3 is present.
    if let Ok(py) = which::which("python3")
        && let Ok(out) = Command::new(&py)
            .args([
                "-c",
                "import sglang; print(getattr(sglang, '__version__', 'installed'))",
            ])
            .output()
        && out.status.success()
    {
        let ver = String::from_utf8_lossy(&out.stdout).trim().to_string();
        found.insert(
            RuntimeKind::Sglang,
            InstalledRuntime {
                kind: RuntimeKind::Sglang,
                binary_path: py,
                version: if ver.is_empty() { None } else { Some(ver) },
            },
        );
    }

    found
}

fn probe_version(binary: &PathBuf) -> Option<String> {
    let out = Command::new(binary).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?.trim();
    if line.is_empty() {
        None
    } else {
        Some(line.to_string())
    }
}

fn detect_system_memory_gb() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let content = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some((kb / (1024.0 * 1024.0) * 10.0).round() / 10.0);
            }
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        let bytes: f64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        Some((bytes / (1024.0 * 1024.0 * 1024.0) * 10.0).round() / 10.0)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Match detected GPUs and host memory against HardwareProfile `detect` rules by descending priority.
pub fn match_profile(gpus: &[DetectedGpu], profiles: &BTreeMap<String, HardwareProfile>) -> String {
    let sys_mem_gb = detect_system_memory_gb();
    let mut candidates: Vec<&HardwareProfile> = profiles.values().collect();
    candidates.sort_by(|a, b| {
        let pa = a.detect.as_ref().map(|d| d.priority).unwrap_or(0);
        let pb = b.detect.as_ref().map(|d| d.priority).unwrap_or(0);
        pb.cmp(&pa)
    });

    for profile in candidates {
        let Some(rule) = &profile.detect else {
            continue;
        };
        if let Some(mem_rule) = &rule.memory
            && let Some(min_gb) = mem_rule.min_total_gb
            && sys_mem_gb.is_some_and(|actual| actual < min_gb)
        {
            continue;
        }
        if let Some(gpu_rule) = &rule.gpu {
            if gpus.len() < gpu_rule.min_count as usize {
                continue;
            }
            let matched = gpus.iter().any(|gpu| {
                let vendor_ok = gpu_rule
                    .vendor
                    .as_deref()
                    .is_none_or(|v| v.eq_ignore_ascii_case(&gpu.vendor));
                let regex_ok = gpu_rule
                    .name_regex
                    .as_deref()
                    .and_then(|pat| Regex::new(pat).ok())
                    .is_none_or(|re| re.is_match(&gpu.name));
                vendor_ok && regex_ok
            });
            if matched {
                return profile.metadata.id.clone();
            }
        }
    }

    "generic-cpu".to_string()
}
