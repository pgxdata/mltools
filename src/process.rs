use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::config::mltools_home;
use crate::config::profile::RuntimeKind;
use crate::runtime::LaunchCommand;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunningInstance {
    pub instance_name: String,
    pub model_name: String,
    pub runtime: RuntimeKind,
    pub profile_id: String,
    pub pid: u32,
    pub internal_port: u16,
    pub log_path: PathBuf,
    pub started_at: DateTime<Utc>,
}

/// Persisted state of running model instances (`~/.mltools/run/instances.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InstanceStore {
    pub instances: BTreeMap<String, RunningInstance>,
}

impl InstanceStore {
    pub fn run_dir() -> PathBuf {
        mltools_home().join("run")
    }

    pub fn logs_dir() -> PathBuf {
        Self::run_dir().join("logs")
    }

    pub fn store_path() -> PathBuf {
        Self::run_dir().join("instances.json")
    }

    pub fn load() -> Result<Self> {
        Self::load_from(&Self::store_path())
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let content = std::fs::read_to_string(path)?;
        let store: Self = serde_json::from_str(&content)?;
        Ok(store)
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&Self::store_path())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    /// Prune dead PIDs from the store and return currently live instances.
    pub fn refresh_live(&mut self) -> Vec<RunningInstance> {
        self.instances.retain(|_, inst| is_pid_alive(inst.pid));
        self.instances.values().cloned().collect()
    }

    /// Find all live instances matching a model alias or exact instance name.
    pub fn matching_instances(&self, target: &str) -> Vec<&RunningInstance> {
        if let Some(exact) = self.instances.get(target)
            && is_pid_alive(exact.pid)
        {
            return vec![exact];
        }
        self.instances
            .values()
            .filter(|i| i.model_name == target && is_pid_alive(i.pid))
            .collect()
    }
}

/// Allocate an available localhost TCP port starting from 18080.
pub fn allocate_internal_port(used_ports: &[u16]) -> Result<u16> {
    for port in 18080..=19999 {
        if used_ports.contains(&port) {
            continue;
        }
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    bail!("No free internal port available in range 18080..19999")
}

/// Spawn a detached runtime process and record its instance metadata.
pub fn spawn_instance(
    instance_name: String,
    model_name: String,
    runtime: RuntimeKind,
    profile_id: String,
    cmd: &LaunchCommand,
    internal_port: u16,
) -> Result<RunningInstance> {
    crate::source::validate_safe_name(&instance_name)?;
    let logs_dir = InstanceStore::logs_dir();
    std::fs::create_dir_all(&logs_dir)?;
    let log_path = logs_dir.join(format!("{instance_name}.log"));

    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .with_context(|| format!("Failed to open log file {}", log_path.display()))?;
    let err_file = log_file.try_clone()?;

    let child = Command::new(&cmd.program)
        .args(&cmd.args)
        .envs(&cmd.env)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(err_file))
        .spawn()
        .with_context(|| {
            format!(
                "Failed to launch `{}`. Make sure the runtime is installed and run `mltools env refresh`.",
                cmd.program
            )
        })?;

    Ok(RunningInstance {
        instance_name,
        model_name,
        runtime,
        profile_id,
        pid: child.id(),
        internal_port,
        log_path,
        started_at: Utc::now(),
    })
}

/// Stop a running instance gracefully (SIGTERM on Unix), escalating to SIGKILL if it does not exit in time.
pub fn stop_instance(inst: &RunningInstance) -> Result<()> {
    if !is_pid_alive(inst.pid) {
        return Ok(());
    }
    #[cfg(unix)]
    {
        let pid_str = inst.pid.to_string();
        let _ = Command::new("kill").args(["-TERM", &pid_str]).status();
        for _ in 0..30 {
            if !is_pid_alive(inst.pid) {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if is_pid_alive(inst.pid) {
            let _ = Command::new("kill").args(["-KILL", &pid_str]).status();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = Command::new("taskkill")
            .args(["/PID", &inst.pid.to_string(), "/F"])
            .status();
    }
    Ok(())
}

/// Check if a process ID is currently alive (excluding Linux zombie processes).
pub fn is_pid_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        if Path::new("/proc").exists() {
            let stat_path = format!("/proc/{pid}/stat");
            let Ok(stat) = std::fs::read_to_string(&stat_path) else {
                return false;
            };
            // Format: "<pid> (<comm>) <state> ..." — find last ')' to handle spaces in comm.
            if let Some(rest) = stat.rsplit_once(')').map(|(_, r)| r.trim_start()) {
                return !rest.starts_with('Z');
            }
            return true;
        }
        Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
    #[cfg(not(unix))]
    {
        Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
            .is_ok_and(|out| {
                out.status.success()
                    && String::from_utf8_lossy(&out.stdout).contains(&pid.to_string())
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_instance_store_roundtrip_and_port_alloc() {
        let tmp = TempDir::new().unwrap();
        let path = tmp.path().join("instances.json");
        let port = allocate_internal_port(&[]).unwrap();
        assert!((18080..=19999).contains(&port));

        let mut store = InstanceStore::default();
        store.instances.insert(
            "qwen7b-1".into(),
            RunningInstance {
                instance_name: "qwen7b-1".into(),
                model_name: "qwen7b".into(),
                runtime: RuntimeKind::LlamaCpp,
                profile_id: "dgx-spark".into(),
                pid: std::process::id(),
                internal_port: port,
                log_path: tmp.path().join("qwen7b-1.log"),
                started_at: Utc::now(),
            },
        );
        store.save_to(&path).unwrap();

        let loaded = InstanceStore::load_from(&path).unwrap();
        assert_eq!(loaded.matching_instances("qwen7b").len(), 1);
        assert_eq!(loaded.matching_instances("qwen7b-1").len(), 1);
    }
}
