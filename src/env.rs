use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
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

    /// Absolute path of the binary the environment probe found for a runtime.
    ///
    /// Runtime adapters launch by absolute path when this is available rather than
    /// resolving the name through `$PATH`, which does not see virtualenvs and other
    /// non-standard prefixes.
    pub fn binary_for(&self, kind: RuntimeKind) -> Option<&Path> {
        self.installed_runtimes
            .get(&kind)
            .map(|r| r.binary_path.as_path())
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
    let nvidia = detect_nvidia_gpus();
    if !nvidia.is_empty() {
        return nvidia;
    }
    detect_other_gpus()
}

/// Probe NVIDIA GPUs via `nvidia-smi`.
fn detect_nvidia_gpus() -> Vec<DetectedGpu> {
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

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
    gpus
}

/// Apple Silicon exposes no `nvidia-smi` equivalent, so the GPU is read from System
/// Profiler. Without this, every Mac reported zero GPUs and could never match a
/// hardware profile, leaving the `mlx-lm` runtime unreachable.
#[cfg(target_os = "macos")]
fn detect_other_gpus() -> Vec<DetectedGpu> {
    let Ok(output) = Command::new("system_profiler")
        .args(["SPDisplaysDataType", "-json"])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    parse_sp_displays_json(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(not(target_os = "macos"))]
fn detect_other_gpus() -> Vec<DetectedGpu> {
    Vec::new()
}

/// Parse `system_profiler SPDisplaysDataType -json` output into detected GPUs.
///
/// Split out from the probe so it can be tested against recorded output. Field names
/// differ between Apple Silicon (`chipset_model`) and Intel Macs (`sppci_model`), and
/// the vendor is reported either as an enumerated `spdisplays_vendor` token or not at
/// all, so both the name and the vendor field are treated as fallbacks for each other.
pub fn parse_sp_displays_json(json: &str) -> Vec<DetectedGpu> {
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json) else {
        return Vec::new();
    };
    let Some(entries) = parsed.get("SPDisplaysDataType").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    let mut gpus = Vec::new();
    for entry in entries {
        // `vram_gb` stays None: Apple Silicon GPU memory is the unified pool the profile
        // already describes, so reporting it as discrete VRAM would be misleading.
        let Some(name) = entry
            .get("chipset_model")
            .or_else(|| entry.get("sppci_model"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        let vendor = entry
            .get("spdisplays_vendor")
            .or_else(|| entry.get("vendor"))
            .and_then(|v| v.as_str())
            .and_then(vendor_token)
            .unwrap_or_else(|| infer_gpu_vendor(name));

        gpus.push(DetectedGpu {
            vendor: vendor.to_string(),
            name: name.to_string(),
            vram_gb: None,
        });
    }
    gpus
}

/// Map System Profiler's enumerated vendor token (`sppci_vendor_amd`, or a bare `AMD`)
/// onto the vendor string hardware profiles use in `detect.gpu.vendor`.
fn vendor_token(raw: &str) -> Option<&'static str> {
    let v = raw.trim().to_ascii_lowercase();
    let v = v.strip_prefix("sppci_vendor_").unwrap_or(&v);
    match v {
        "apple" => Some("apple"),
        "amd" | "ati" => Some("amd"),
        "intel" => Some("intel"),
        "nvidia" => Some("nvidia"),
        _ => None,
    }
}

fn infer_gpu_vendor(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    if n.contains("apple") {
        "apple"
    } else if n.contains("nvidia")
        || n.contains("geforce")
        || n.contains("quadro")
        || n.contains("tesla")
        || n.contains("rtx")
        || n.contains("gtx")
    {
        "nvidia"
    } else if n.contains("radeon") || n.contains("amd") {
        "amd"
    } else if n.contains("intel") || n.contains("iris") {
        "intel"
    } else {
        "unknown"
    }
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

/// Total host memory in GB, used both to evaluate `detect.memory` rules and to draft
/// hardware profiles. Returns `None` where it cannot be determined.
pub fn detect_system_memory_gb() -> Option<f64> {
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
    match_profile_with(gpus, profiles, detect_system_memory_gb())
}

/// Host-memory-injected form of [`match_profile`], so profile selection can be tested
/// independently of the machine running the tests.
pub fn match_profile_with(
    gpus: &[DetectedGpu],
    profiles: &BTreeMap<String, HardwareProfile>,
    sys_mem_gb: Option<f64>,
) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::load_profiles;

    /// Shape of `system_profiler SPDisplaysDataType -json` on Apple Silicon.
    const APPLE_SILICON: &str = r#"{
      "SPDisplaysDataType": [
        {
          "chipset_model": "Apple M4 Max",
          "sppci_model": "Apple M4 Max",
          "metal": { "support": 1, "family": "metal3", "memory": "Unified" }
        }
      ]
    }"#;

    /// Verbatim shape captured from an Intel iMac with a discrete AMD GPU. Note the
    /// `spdisplays_*` key names and the enumerated vendor token, which differ from the
    /// Apple Silicon shape above.
    const INTEL_DGPU: &str = r#"{
      "SPDisplaysDataType": [
        {
          "_name": "kHW_AMDRadeonPro580Item",
          "spdisplays_metal": "spdisplays_supported",
          "spdisplays_vendor": "sppci_vendor_amd",
          "spdisplays_vram": "8 GB",
          "sppci_bus": "spdisplays_pcie_device",
          "sppci_device_type": "spdisplays_gpu",
          "sppci_model": "Radeon Pro 580"
        }
      ]
    }"#;

    #[test]
    fn test_parse_apple_silicon_displays() {
        let gpus = parse_sp_displays_json(APPLE_SILICON);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vendor, "apple");
        assert_eq!(gpus[0].name, "Apple M4 Max");
        // Unified memory is not discrete VRAM.
        assert_eq!(gpus[0].vram_gb, None);
    }

    #[test]
    fn test_parse_intel_discrete_gpu() {
        let gpus = parse_sp_displays_json(INTEL_DGPU);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vendor, "amd");
        assert_eq!(gpus[0].name, "Radeon Pro 580");
    }

    #[test]
    fn test_parse_displays_nested_entries_are_ignored() {
        // A GPU entry carries its monitors under spdisplays_ndrvs; those must not be
        // reported as additional GPUs.
        let json = r#"{
          "SPDisplaysDataType": [{
            "chipset_model": "Apple M4 Max",
            "spdisplays_ndrvs": [{ "_name": "Studio Display" }, { "_name": "LG Ultrafine" }]
          }]
        }"#;
        let gpus = parse_sp_displays_json(json);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Apple M4 Max");
    }

    #[test]
    fn test_vendor_token() {
        assert_eq!(vendor_token("sppci_vendor_apple"), Some("apple"));
        assert_eq!(vendor_token("sppci_vendor_amd"), Some("amd"));
        assert_eq!(vendor_token("AMD"), Some("amd"));
        assert_eq!(vendor_token("sppci_vendor_unknown"), None);
        assert_eq!(vendor_token(""), None);
    }

    #[test]
    fn test_parse_sp_displays_degenerate_input() {
        assert!(parse_sp_displays_json("").is_empty());
        assert!(parse_sp_displays_json("not json").is_empty());
        assert!(parse_sp_displays_json("{}").is_empty());
        assert!(parse_sp_displays_json(r#"{"SPDisplaysDataType": []}"#).is_empty());
        // Entries with no usable model name are skipped rather than reported blank.
        assert!(parse_sp_displays_json(r#"{"SPDisplaysDataType": [{"metal": {}}]}"#).is_empty());
        // `sppci_model` is used when `chipset_model` is absent.
        let gpus =
            parse_sp_displays_json(r#"{"SPDisplaysDataType": [{"sppci_model": "Apple M3"}]}"#);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "Apple M3");
    }

    #[test]
    fn test_infer_gpu_vendor() {
        assert_eq!(infer_gpu_vendor("Apple M4 Max"), "apple");
        assert_eq!(infer_gpu_vendor("NVIDIA GeForce RTX 4090"), "nvidia");
        assert_eq!(infer_gpu_vendor("Radeon Pro 5500M"), "amd");
        assert_eq!(infer_gpu_vendor("Intel Iris Plus Graphics"), "intel");
        assert_eq!(infer_gpu_vendor("Mystery Accelerator"), "unknown");
    }

    /// The regression this change fixes: a Mac must be able to select its own profile.
    #[test]
    fn test_apple_silicon_host_selects_apple_profile() {
        let profiles = load_profiles().expect("built-in profiles");
        let gpus = parse_sp_displays_json(APPLE_SILICON);

        assert_eq!(
            match_profile_with(&gpus, &profiles, Some(128.0)),
            "apple-m4-max-128g"
        );
        // Below every M4 Max profile's `detect.memory.min_total_gb`, so no profile may
        // claim it — matching here would over-declare memory.
        assert_eq!(
            match_profile_with(&gpus, &profiles, Some(24.0)),
            "generic-cpu"
        );
    }

    #[test]
    fn test_host_without_gpus_falls_back_to_cpu() {
        let profiles = load_profiles().expect("built-in profiles");
        assert_eq!(
            match_profile_with(&[], &profiles, Some(16.0)),
            "generic-cpu"
        );
    }

    /// A non-Apple GPU must not be captured by the Apple Silicon profile.
    #[test]
    fn test_non_apple_gpu_does_not_select_apple_profile() {
        let profiles = load_profiles().expect("built-in profiles");
        let gpus = vec![DetectedGpu {
            vendor: "nvidia".into(),
            name: "NVIDIA GB10".into(),
            vram_gb: Some(119.0),
        }];
        assert_eq!(
            match_profile_with(&gpus, &profiles, Some(128.0)),
            "dgx-spark"
        );
    }

    fn apple_gpu(name: &str) -> Vec<DetectedGpu> {
        vec![DetectedGpu {
            vendor: "apple".into(),
            name: name.to_string(),
            vram_gb: None,
        }]
    }

    /// Chip-name patterns must be anchored: an unanchored "Apple M4" also matches
    /// "Apple M4 Pro", which would plan a 24GB M4 Pro against a 32GB profile and
    /// over-declare memory.
    #[test]
    fn test_apple_m4_family_resolves_to_the_right_profile() {
        let profiles = load_profiles().expect("built-in profiles");

        let cases: &[(&str, f64, &str)] = &[
            // Exact match on the shipped configuration.
            ("Apple M4", 32.0, "apple-m4-32g"),
            ("Apple M4 Pro", 48.0, "apple-m4-pro-48g"),
            ("Apple M4 Max", 36.0, "apple-m4-max-36g"),
            ("Apple M4 Max", 128.0, "apple-m4-max-128g"),
            // More memory than declared: conservative, so it is safe to reuse a lower tier.
            ("Apple M4 Pro", 64.0, "apple-m4-pro-48g"),
            ("Apple M4 Max", 64.0, "apple-m4-max-36g"),
            // Less memory than any profile declares: must fall back rather than over-declare.
            ("Apple M4", 16.0, "generic-cpu"),
            ("Apple M4 Pro", 24.0, "generic-cpu"),
            ("Apple M4 Max", 24.0, "generic-cpu"),
            // Chips with no profile yet.
            ("Apple M3", 64.0, "generic-cpu"),
            ("Apple M2 Ultra", 192.0, "generic-cpu"),
        ];

        for (chip, mem_gb, expected) in cases {
            let got = match_profile_with(&apple_gpu(chip), &profiles, Some(*mem_gb));
            assert_eq!(
                got, *expected,
                "chip '{chip}' @ {mem_gb}GB resolved wrongly"
            );
        }
    }

    /// A host whose GPU is not Apple Silicon must not reach any Apple profile.
    #[test]
    fn test_non_apple_gpu_stays_off_apple_profiles() {
        let profiles = load_profiles().expect("built-in profiles");
        let gpus = vec![DetectedGpu {
            vendor: "amd".into(),
            name: "Radeon Pro 580".into(),
            vram_gb: None,
        }];
        assert_eq!(
            match_profile_with(&gpus, &profiles, Some(8.0)),
            "generic-cpu"
        );
    }
}
