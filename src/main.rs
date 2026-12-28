use anyhow::{Result, bail};
use clap::Parser;
use serde_json::Value;

use mltools::cli::{Cli, Commands, EnvAction, ProfileAction, RecipeAction};
use mltools::config::profile::ParamMap;
use mltools::config::{load_profiles, load_recipes};
use mltools::env::CachedEnvironment;
use mltools::planner::{find_matching_recipe, resolve_plan, resolve_plan_with_installed};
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
            ProfileAction::Use { id } => {
                let profiles = load_profiles()?;
                if !profiles.contains_key(&id) {
                    bail!(
                        "Profile '{id}' not found. Run `mltools profile ls` to see available profiles."
                    );
                }
                let mut env = CachedEnvironment::load_or_detect(&profiles)?;
                env.active_profile_id = id.clone();
                env.save()?;
                if cli.json {
                    println!("{}", serde_json::json!({ "active_profile_id": id }));
                } else if !cli.quiet {
                    ui::print_success(&format!("Active hardware profile set to '{id}'"), color);
                }
            }
            ProfileAction::Init { id } => {
                mltools::source::validate_safe_name(&id)?;
                let profiles = load_profiles()?;
                let env = CachedEnvironment::load_or_detect(&profiles)?;
                let dest = mltools::config::mltools_home()
                    .join("profiles")
                    .join("hardware")
                    .join(format!("{id}.yaml"));
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent)?;
                }

                let (mem_type, total_gb, tier, gpu_count, backends) =
                    if let Some(gpu) = env.gpus.first() {
                        let vram = gpu.vram_gb.unwrap_or(24.0);
                        let t = if vram >= 75.0 {
                            "vram-80g"
                        } else if vram >= 30.0 {
                            "vram-32g"
                        } else if vram >= 20.0 {
                            "vram-24g"
                        } else if vram >= 14.0 {
                            "vram-16g"
                        } else {
                            "vram-12g"
                        };
                        ("discrete", vram, t, env.gpus.len(), "[cuda, cpu]")
                    } else {
                        ("cpu-only", 16.0, "cpu-only", 0, "[cpu]")
                    };

                let ngl = if gpu_count > 0 { -1 } else { 0 };
                let yaml = format!(
                    concat!(
                        "apiVersion: mltools/v1\n",
                        "kind: HardwareProfile\n\n",
                        "metadata:\n",
                        "  id: {id}\n",
                        "  name: \"{id}\"\n",
                        "  tier: {tier}\n\n",
                        "hardware:\n",
                        "  gpu_count: {gpu_count}\n",
                        "  memory:\n",
                        "    type: {mem_type}\n",
                        "    total_gb: {total_gb:.0}\n",
                        "  backends: {backends}\n\n",
                        "defaults:\n",
                        "  llama.cpp:\n",
                        "    gpu_layers: {ngl}\n",
                        "    flash_attn: true\n",
                    ),
                    id = id,
                    tier = tier,
                    gpu_count = gpu_count,
                    mem_type = mem_type,
                    total_gb = total_gb,
                    backends = backends,
                    ngl = ngl,
                );
                std::fs::write(&dest, yaml)?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({ "created": dest.display().to_string() })
                    );
                } else {
                    ui::print_success(
                        &format!("Created draft HardwareProfile at {}", dest.display()),
                        color,
                    );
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
            RecipeAction::Init { model } => {
                let reg = ModelRegistry::load()?;
                let Some(meta) = reg.get(&model) else {
                    bail!("Model '{model}' not found. Run `mltools ls` first.");
                };
                let dest = mltools::config::mltools_home()
                    .join("profiles")
                    .join("recipes")
                    .join(format!("{}.yaml", meta.name));
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let arch = meta.architecture.as_deref().unwrap_or("llama");
                let ctx = meta.max_context_size.unwrap_or(16384);
                let yaml = format!(
                    concat!(
                        "apiVersion: mltools/v1\n",
                        "kind: ModelRecipe\n\n",
                        "metadata:\n",
                        "  id: {id}\n",
                        "  description: \"Custom recipe for {id}\"\n\n",
                        "match:\n",
                        "  architecture: {arch}\n",
                        "  format: [{fmt}]\n\n",
                        "model_defaults:\n",
                        "  chat_template: auto\n",
                        "  recommended_ctx: {ctx}\n\n",
                        "overrides:\n",
                        "  by_tier:\n",
                        "    vram-24g:\n",
                        "      {fmt}:\n",
                        "        params:\n",
                        "          context_size: {ctx}\n",
                    ),
                    id = meta.name,
                    arch = arch,
                    fmt = meta.format,
                    ctx = ctx,
                );
                std::fs::write(&dest, yaml)?;
                if cli.json {
                    println!(
                        "{}",
                        serde_json::json!({ "created": dest.display().to_string() })
                    );
                } else {
                    ui::print_success(
                        &format!("Created draft ModelRecipe at {}", dest.display()),
                        color,
                    );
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

            let matched_recipe = find_matching_recipe(meta, &recipes);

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
            prompt,
            detach,
            name,
            replicas,
            profile,
            context_size,
        } => {
            let live_ui = ui::use_live_ui(cli.json, cli.quiet);
            let show_timeline = !cli.json && !cli.quiet;
            if show_timeline {
                ui::print_run_banner(&model, live_ui);
            }

            // Step 1: Model resolution / pull
            let t_model = std::time::Instant::now();
            let reg = ModelRegistry::load()?;
            let (meta, origin_tag) = if let Some(m) = reg.get(&model) {
                (m.clone(), "registry")
            } else {
                let pulled = pull_model(&model, name.as_deref(), false, live_ui).await?;
                let tag = match &pulled.source {
                    mltools::config::model::ModelSource::HuggingFace {
                        revision: Some(r), ..
                    } if r == "hf-cache" => "HF cache",
                    _ => "pulled",
                };
                (pulled, tag)
            };
            if show_timeline {
                ui::print_step_done(
                    "Model",
                    &format!(
                        "{} ({} · {} · {})",
                        meta.name,
                        origin_tag,
                        meta.format,
                        format_bytes(meta.size_bytes)
                    ),
                    t_model.elapsed(),
                    live_ui,
                );
            }

            // Step 2: Execution Plan resolution
            let t_plan = std::time::Instant::now();
            let profiles = load_profiles()?;
            let recipes = load_recipes()?;
            let env = CachedEnvironment::load_or_detect(&profiles)?;

            let target_profile_id = profile.as_deref().unwrap_or(&env.active_profile_id);
            let Some(hw_profile) = profiles.get(target_profile_id) else {
                bail!("Profile '{target_profile_id}' not found.");
            };

            let matched_recipe = find_matching_recipe(&meta, &recipes);

            let mut cli_overrides = ParamMap::new();
            if let Some(ctx) = context_size {
                cli_overrides.insert("context_size".to_string(), Value::from(ctx));
            }

            let installed: Vec<_> = env.installed_runtimes.keys().copied().collect();
            let plan = resolve_plan_with_installed(
                &meta,
                hw_profile,
                matched_recipe,
                None,
                &cli_overrides,
                &installed,
            );
            if show_timeline {
                let ctx_str = plan
                    .params
                    .get("context_size")
                    .map(|p| p.value.to_string())
                    .unwrap_or_else(|| "auto".into());
                ui::print_step_done(
                    "Plan",
                    &format!(
                        "profile: {} · runtime: {} · ctx: {}",
                        plan.profile_id, plan.runtime, ctx_str
                    ),
                    t_plan.elapsed(),
                    live_ui,
                );
            }

            let mut store = InstanceStore::load()?;
            store.refresh_live();

            if !detach && replicas > 1 {
                bail!("`--replicas > 1` requires `--detach` (`-d`).");
            }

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

            // Step 3 & 4: Wait for runtime health, then stream response or interactive chat
            if !detach && let Some(first) = launched.first() {
                let t_load = std::time::Instant::now();
                let base_msg = format!(
                    "Starting {} on :{} and loading weights...",
                    first.runtime, first.internal_port
                );
                let sp = ui::new_timeline_spinner("Loading", base_msg.clone(), live_ui);
                let client = reqwest::Client::new();
                let health_url = format!("http://127.0.0.1:{}/v1/models", first.internal_port);
                let mut ready = false;
                let mut interrupted = false;
                for _ in 0..120 {
                    if !mltools::process::is_pid_alive(first.pid) {
                        break;
                    }
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {
                            interrupted = true;
                            break;
                        }
                        res = client.get(&health_url).send() => {
                            if let Ok(r) = res && r.status().is_success() {
                                ready = true;
                                break;
                            }
                        }
                    }
                    if live_ui && let Some(last) = ui::tail_last_line(&first.log_path, 56) {
                        sp.set_message(format!("{} | {}", first.runtime, last));
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                }
                sp.finish_and_clear();

                if interrupted || !ready {
                    let _ = stop_instance(first);
                    store.instances.remove(&first.instance_name);
                    let _ = store.save();
                    if interrupted {
                        bail!("Interrupted while waiting for runtime to start.");
                    }
                    if show_timeline {
                        ui::print_step_fail(
                            "Loading",
                            &format!(
                                "Runtime '{}' did not become ready in time",
                                first.instance_name
                            ),
                            live_ui,
                        );
                        for line in ui::tail_lines(&first.log_path, 5) {
                            eprintln!("│    {line}");
                        }
                        ui::print_timeline_end(live_ui);
                    }
                    bail!(
                        "Runtime '{}' failed to start. Check `mltools logs {}`.",
                        first.instance_name,
                        first.instance_name
                    );
                }

                if show_timeline {
                    ui::print_step_done(
                        "Ready",
                        &format!(
                            "{} (pid {} · :{})",
                            first.runtime, first.pid, first.internal_port
                        ),
                        t_load.elapsed(),
                        live_ui,
                    );
                    ui::print_timeline_end(live_ui);
                }

                let chat_res: Result<()> = tokio::select! {
                    _ = tokio::signal::ctrl_c() => Ok(()),
                    res = async {
                        if let Some(user_prompt) = prompt {
                            let messages = vec![serde_json::json!({
                                "role": "user",
                                "content": user_prompt
                            })];
                            mltools::chat::stream_chat_turn(
                                &client,
                                first.internal_port,
                                &first.model_name,
                                &messages,
                                live_ui,
                                cli.json,
                            )
                            .await?;
                        } else {
                            mltools::chat::run_interactive_chat(
                                &client,
                                first.internal_port,
                                &first.model_name,
                                live_ui,
                            )
                            .await?;
                        }
                        Ok(())
                    } => res,
                };

                // Always clean up temporary foreground instance (even on error or Ctrl+C)
                let _ = stop_instance(first);
                store.instances.remove(&first.instance_name);
                let _ = store.save();
                chat_res?;
            } else if cli.json {
                println!("{}", serde_json::to_string_pretty(&launched)?);
            } else if !cli.quiet {
                for inst in &launched {
                    ui::print_step_done(
                        "Started",
                        &format!(
                            "'{}' (runtime: {} · pid: {} · :{})",
                            inst.instance_name, inst.runtime, inst.pid, inst.internal_port
                        ),
                        std::time::Duration::from_secs(0),
                        live_ui,
                    );
                }
                ui::print_timeline_end(live_ui);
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
        Commands::Logs {
            name,
            lines,
            follow,
        } => {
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
                if follow {
                    let mut offset = content.len() as u64;
                    loop {
                        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                        if let Ok(meta) = std::fs::metadata(&inst.log_path)
                            && meta.len() > offset
                        {
                            use std::io::{Read, Seek, SeekFrom};
                            let mut f = std::fs::File::open(&inst.log_path)?;
                            f.seek(SeekFrom::Start(offset))?;
                            let mut chunk = String::new();
                            let n = f.read_to_string(&mut chunk)?;
                            if n > 0 {
                                print!("{chunk}");
                                offset += n as u64;
                            }
                        }
                    }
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
