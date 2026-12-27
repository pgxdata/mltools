use anyhow::{Result, bail};
use clap::Parser;
use serde_json::Value;

use mltools::cli::{Cli, Commands, EnvAction, ProfileAction, RecipeAction};
use mltools::config::profile::ParamMap;
use mltools::config::{load_profiles, load_recipes};
use mltools::env::CachedEnvironment;
use mltools::planner::resolve_plan;
use mltools::process::{InstanceStore, allocate_internal_port, spawn_instance, stop_instance};
use mltools::proxy::run_proxy_server;
use mltools::registry::ModelRegistry;
use mltools::runtime::build_launch_command;
use mltools::source::pull_model;
use mltools::ui;

fn format_bytes(bytes: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const KB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let color = ui::use_color(cli.json, cli.quiet);

    match cli.command {
        Commands::Env { action } => {
            let profiles = load_profiles()?;
            let env = match action {
                EnvAction::Show => CachedEnvironment::load_or_detect(&profiles)?,
                EnvAction::Refresh => {
                    let sp =
                        ui::new_spinner("Probing host hardware and installed runtimes...", color);
                    let refreshed = CachedEnvironment::refresh(&profiles)?;
                    sp.finish_and_clear();
                    if !cli.json && !cli.quiet {
                        ui::print_success(
                            &format!(
                                "Environment cache updated ({})",
                                CachedEnvironment::cache_path().display()
                            ),
                            color,
                        );
                    }
                    refreshed
                }
            };

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&env)?);
            } else {
                ui::print_header("Host Environment (Cached)", color);
                println!("  OS / Arch       : {} / {}", env.os, env.arch);
                println!("  CPU Cores       : {}", env.cpu_cores);
                println!("  Active Profile  : {}", env.active_profile_id);
                println!("  Detected At     : {}", env.detected_at.to_rfc3339());

                ui::print_header("Detected GPUs", color);
                if env.gpus.is_empty() {
                    println!("  (none — using CPU fallback)");
                } else {
                    let mut tbl = ui::new_table(&["Vendor", "Name", "VRAM (GB)"], color);
                    for g in &env.gpus {
                        tbl.add_row(vec![
                            g.vendor.clone(),
                            g.name.clone(),
                            g.vram_gb
                                .map(|v| format!("{v:.1}"))
                                .unwrap_or_else(|| "-".into()),
                        ]);
                    }
                    println!("{tbl}");
                }

                ui::print_header("Installed Runtimes", color);
                if env.installed_runtimes.is_empty() {
                    println!(
                        "  (none detected on PATH — install llama-server, ollama, vllm, sglang, or trtllm-serve)"
                    );
                } else {
                    let mut tbl = ui::new_table(&["Runtime", "Binary", "Version"], color);
                    for rt in env.installed_runtimes.values() {
                        tbl.add_row(vec![
                            rt.kind.to_string(),
                            rt.binary_path.display().to_string(),
                            rt.version.clone().unwrap_or_else(|| "-".into()),
                        ]);
                    }
                    println!("{tbl}");
                }
            }
        }
        Commands::Profile { action } => match action {
            ProfileAction::Ls => {
                let profiles = load_profiles()?;
                if cli.json {
                    let list: Vec<_> = profiles.values().collect();
                    println!("{}", serde_json::to_string_pretty(&list)?);
                } else {
                    let mut tbl =
                        ui::new_table(&["Profile ID", "Name", "Tier", "Memory", "Backends"], color);
                    for p in profiles.values() {
                        tbl.add_row(vec![
                            p.metadata.id.clone(),
                            p.metadata.display_name().to_string(),
                            p.metadata.tier.to_string(),
                            format!(
                                "{:.0} GB ({})",
                                p.hardware.memory.total_gb, p.hardware.memory.memory_type
                            ),
                            p.hardware.backends.join(", "),
                        ]);
                    }
                    println!("{tbl}");
                }
            }
            ProfileAction::Validate => {
                let profiles = load_profiles()?;
                let recipes = load_recipes()?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({
                            "valid": true,
                            "profiles": profiles.len(),
                            "recipes": recipes.len(),
                        })
                    );
                } else {
                    ui::print_success(
                        &format!(
                            "Validated {} hardware profiles and {} model recipes.",
                            profiles.len(),
                            recipes.len()
                        ),
                        color,
                    );
                }
            }
        },
        Commands::Recipe { action } => match action {
            RecipeAction::Ls => {
                let recipes = load_recipes()?;
                if cli.json {
                    let list: Vec<_> = recipes.values().collect();
                    println!("{}", serde_json::to_string_pretty(&list)?);
                } else {
                    let mut tbl = ui::new_table(&["Recipe ID", "Family", "Description"], color);
                    for r in recipes.values() {
                        tbl.add_row(vec![
                            r.metadata.id.clone(),
                            r.match_rule
                                .model_family
                                .clone()
                                .unwrap_or_else(|| "-".into()),
                            r.metadata.description.clone(),
                        ]);
                    }
                    println!("{tbl}");
                }
            }
        },
        Commands::Pull {
            source,
            name,
            symlink,
        } => {
            let meta = pull_model(&source, name.as_deref(), symlink, color).await?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&meta)?);
            } else if !cli.quiet {
                ui::print_success(
                    &format!(
                        "Registered '{}' ({}, {})",
                        meta.name,
                        meta.format,
                        format_bytes(meta.size_bytes)
                    ),
                    color,
                );
            }
        }
        Commands::Ls => {
            let reg = ModelRegistry::load()?;
            let models = reg.list();
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&models)?);
            } else if models.is_empty() {
                println!("No models registered yet. Try `mltools pull <source>`.");
            } else {
                let mut tbl = ui::new_table(
                    &["Name", "Format", "Size", "Arch", "Quant", "Source"],
                    color,
                );
                for m in models {
                    tbl.add_row(vec![
                        m.name.clone(),
                        m.format.to_string(),
                        format_bytes(m.size_bytes),
                        m.architecture.clone().unwrap_or_else(|| "-".into()),
                        m.quantization.clone().unwrap_or_else(|| "-".into()),
                        m.source.to_string(),
                    ]);
                }
                println!("{tbl}");
            }
        }
        Commands::Show {
            model,
            profile,
            explain,
        } => {
            let reg = ModelRegistry::load()?;
            let Some(meta) = reg.get(&model) else {
                bail!("Model '{model}' not found. Run `mltools ls` to list registered models.");
            };
            let profiles = load_profiles()?;
            let recipes = load_recipes()?;
            let env = CachedEnvironment::load_or_detect(&profiles)?;

            let target_profile_id = profile.as_deref().unwrap_or(&env.active_profile_id);
            let Some(hw_profile) = profiles.get(target_profile_id) else {
                bail!("Profile '{target_profile_id}' not found.");
            };

            let matched_recipe = recipes.values().find(|r| {
                r.match_rule
                    .architecture
                    .as_deref()
                    .is_some_and(|a| meta.architecture.as_deref() == Some(a))
            });

            let plan = resolve_plan(meta, hw_profile, matched_recipe, None, &ParamMap::new());
            let launch = build_launch_command(&plan, &meta.local_path, 18080);

            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "model": meta,
                        "plan": plan,
                        "command": format!("{} {}", launch.program, launch.args.join(" ")),
                    })
                );
            } else {
                ui::print_header(&format!("Model: {}", meta.name), color);
                println!("  Format       : {}", meta.format);
                println!("  Size         : {}", format_bytes(meta.size_bytes));
                println!(
                    "  Architecture : {}",
                    meta.architecture.as_deref().unwrap_or("-")
                );
                println!(
                    "  Layers / Ctx : {} / {}",
                    meta.num_layers
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "-".into()),
                    meta.max_context_size
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "-".into())
                );
                println!("  Local Path   : {}", meta.local_path.display());

                ui::print_header(
                    &format!(
                        "Execution Plan (profile: {}, runtime: {})",
                        plan.profile_id, plan.runtime
                    ),
                    color,
                );
                let headers: &[&str] = if explain {
                    &["Parameter", "Value", "Source Layer"]
                } else {
                    &["Parameter", "Value"]
                };
                let mut tbl = ui::new_table(headers, color);
                for (k, rp) in &plan.params {
                    if explain {
                        tbl.add_row(vec![k.clone(), rp.value.to_string(), rp.source.clone()]);
                    } else {
                        tbl.add_row(vec![k.clone(), rp.value.to_string()]);
                    }
                }
                println!("{tbl}");
                println!(
                    "  Command      : {} {}",
                    launch.program,
                    launch.args.join(" ")
                );
            }
        }
        Commands::Rm { name } => {
            let mut reg = ModelRegistry::load()?;
            let removed = reg.remove(&name)?;
            reg.save()?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&removed)?);
            } else if !cli.quiet {
                ui::print_success(&format!("Removed model '{}'", removed.name), color);
            }
        }
        Commands::Prune => {
            let freed = ModelRegistry::prune_tmp()?;
            if cli.json {
                println!("{}", serde_json::json!({ "freed_bytes": freed }));
            } else if !cli.quiet {
                ui::print_success(
                    &format!("Pruned temporary cache ({})", format_bytes(freed)),
                    color,
                );
            }
        }
        Commands::Run {
            model,
            prompt: _,
            detach: _,
            name,
            replicas,
            profile,
            context_size,
        } => {
            let reg = ModelRegistry::load()?;
            let meta = if let Some(m) = reg.get(&model) {
                m.clone()
            } else {
                pull_model(&model, name.as_deref(), false, color).await?
            };

            let profiles = load_profiles()?;
            let recipes = load_recipes()?;
            let env = CachedEnvironment::load_or_detect(&profiles)?;

            let target_profile_id = profile.as_deref().unwrap_or(&env.active_profile_id);
            let Some(hw_profile) = profiles.get(target_profile_id) else {
                bail!("Profile '{target_profile_id}' not found.");
            };

            let matched_recipe = recipes.values().find(|r| {
                r.match_rule
                    .architecture
                    .as_deref()
                    .is_some_and(|a| meta.architecture.as_deref() == Some(a))
            });

            let mut cli_overrides = ParamMap::new();
            if let Some(ctx) = context_size {
                cli_overrides.insert("context_size".to_string(), Value::from(ctx));
            }

            let plan = resolve_plan(&meta, hw_profile, matched_recipe, None, &cli_overrides);
            let mut store = InstanceStore::load()?;
            store.refresh_live();

            let count = replicas.max(1);
            let mut launched = Vec::new();
            for i in 0..count {
                let used_ports: Vec<u16> = store
                    .instances
                    .values()
                    .map(|inst| inst.internal_port)
                    .collect();
                let port = allocate_internal_port(&used_ports)?;
                let inst_name = match (&name, count) {
                    (Some(n), 1) => n.clone(),
                    (Some(n), _) => format!("{n}-{}", i + 1),
                    (None, 1) => meta.name.clone(),
                    (None, _) => format!("{}-{}", meta.name, i + 1),
                };

                let cmd = build_launch_command(&plan, &meta.local_path, port);
                let inst = spawn_instance(
                    inst_name.clone(),
                    meta.name.clone(),
                    plan.runtime,
                    plan.profile_id.clone(),
                    &cmd,
                    port,
                )?;
                store.instances.insert(inst_name, inst.clone());
                launched.push(inst);
            }
            store.save()?;

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&launched)?);
            } else if !cli.quiet {
                for inst in &launched {
                    ui::print_success(
                        &format!(
                            "Started '{}' (runtime: {}, pid: {}, internal port: {})",
                            inst.instance_name, inst.runtime, inst.pid, inst.internal_port
                        ),
                        color,
                    );
                }
            }
        }
        Commands::Ps => {
            let mut store = InstanceStore::load()?;
            let live = store.refresh_live();
            store.save()?;

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&live)?);
            } else if live.is_empty() {
                println!("No running model instances. Start one with `mltools run -d <model>`.");
            } else {
                let mut tbl = ui::new_table(
                    &["Instance", "Model", "Runtime", "Profile", "PID", "Port"],
                    color,
                );
                for inst in live {
                    tbl.add_row(vec![
                        inst.instance_name,
                        inst.model_name,
                        inst.runtime.to_string(),
                        inst.profile_id,
                        inst.pid.to_string(),
                        inst.internal_port.to_string(),
                    ]);
                }
                println!("{tbl}");
            }
        }
        Commands::Logs { name, lines } => {
            let store = InstanceStore::load()?;
            let Some(inst) = store.instances.get(&name) else {
                bail!("Instance '{name}' not found. Run `mltools ps` to list active instances.");
            };
            if !inst.log_path.exists() {
                println!("(no logs yet at {})", inst.log_path.display());
            } else {
                let content = std::fs::read_to_string(&inst.log_path)?;
                let all_lines: Vec<&str> = content.lines().collect();
                let start = all_lines.len().saturating_sub(lines);
                for line in &all_lines[start..] {
                    println!("{line}");
                }
            }
        }
        Commands::Stop { name, all } => {
            let mut store = InstanceStore::load()?;
            let targets: Vec<String> = if all {
                store.instances.keys().cloned().collect()
            } else if let Some(n) = name {
                vec![n]
            } else {
                bail!("Specify an instance name or pass `--all`.");
            };

            let mut stopped = Vec::new();
            for t in targets {
                if let Some(inst) = store.instances.remove(&t) {
                    stop_instance(&inst)?;
                    stopped.push(inst.instance_name);
                }
            }
            store.save()?;

            if cli.json {
                println!("{}", serde_json::json!({ "stopped": stopped }));
            } else if !cli.quiet {
                if stopped.is_empty() {
                    println!("No matching running instances found.");
                } else {
                    for s in stopped {
                        ui::print_success(&format!("Stopped '{s}'"), color);
                    }
                }
            }
        }
        Commands::Serve { port } => {
            if !cli.json && !cli.quiet {
                ui::print_success(
                    &format!(
                        "Single-port reverse proxy listening on http://0.0.0.0:{port} (routing by `model` field)"
                    ),
                    color,
                );
            }
            run_proxy_server(port).await?;
        }
    }

    Ok(())
}
