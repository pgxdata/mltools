use anyhow::{Result, bail};
use serde_json::Value;

use mltools::config::profile::ParamMap;
use mltools::config::{load_profiles, load_recipes};
use mltools::env::CachedEnvironment;
use mltools::planner::{find_matching_recipe, resolve_plan_with_installed};
use mltools::process::{InstanceStore, allocate_internal_port, spawn_instance, stop_instance};
use mltools::proxy::run_proxy_server;
use mltools::registry::ModelRegistry;
use mltools::runtime::build_launch_command;
use mltools::source::{pull_model, reindex_model};
use mltools::ui;

use super::{OutputOpts, format_bytes};

pub struct RunArgs {
    pub model: String,
    pub prompt: Option<String>,
    pub detach: bool,
    pub name: Option<String>,
    pub replicas: u32,
    pub profile: Option<String>,
    pub context_size: Option<u32>,
}

pub async fn handle_run(args: RunArgs, opts: OutputOpts) -> Result<()> {
    let live_ui = ui::use_live_ui(opts.json, opts.quiet);
    let show_timeline = !opts.json && !opts.quiet;
    if show_timeline {
        ui::print_run_banner(&args.model, live_ui);
    }

    // Step 1: Model resolution / pull
    let t_model = std::time::Instant::now();
    let mut reg = ModelRegistry::load()?;
    let (meta, origin_tag) = if let Some(found) = reg.get_flexible(&args.model).cloned() {
        // An entry may still point at a whole snapshot directory, registered before
        // directory resolution existed. Narrow it to the weight file so the plan sees
        // the real size and the runtime gets a path it can load.
        match reindex_model(&found) {
            Ok(corrected) if corrected != found => {
                reg.upsert(corrected.clone());
                if show_timeline && let Err(e) = reg.save() {
                    eprintln!("│    warning: could not persist re-indexed model: {e}");
                }
                (corrected, "registry · re-indexed")
            }
            Ok(unchanged) => (unchanged, "registry"),
            Err(e) => {
                if show_timeline {
                    eprintln!("│    warning: could not re-index '{}': {e}", found.name);
                }
                (found, "registry")
            }
        }
    } else {
        let pulled = pull_model(&args.model, args.name.as_deref(), false, live_ui).await?;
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

    let target_profile_id = args.profile.as_deref().unwrap_or(&env.active_profile_id);
    let Some(hw_profile) = profiles.get(target_profile_id) else {
        bail!("Profile '{target_profile_id}' not found.");
    };

    let matched_recipe = find_matching_recipe(&meta, &recipes);

    let mut cli_overrides = ParamMap::new();
    if let Some(ctx) = args.context_size {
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

    if !args.detach && args.replicas > 1 {
        bail!("`--replicas > 1` requires `--detach` (`-d`).");
    }

    let count = args.replicas.max(1);
    let mut launched = Vec::new();
    for i in 0..count {
        let used_ports: Vec<u16> = store
            .instances
            .values()
            .map(|inst| inst.internal_port)
            .collect();
        let port = allocate_internal_port(&used_ports)?;
        let inst_name = match (&args.name, count) {
            (Some(n), 1) => n.clone(),
            (Some(n), _) => format!("{n}-{}", i + 1),
            (None, 1) => meta.name.clone(),
            (None, _) => format!("{}-{}", meta.name, i + 1),
        };

        let cmd = build_launch_command(&plan, &meta.local_path, port, env.binary_for(plan.runtime));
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
    if !args.detach
        && let Some(first) = launched.first()
    {
        let t_load = std::time::Instant::now();
        let base_msg = format!(
            "Starting {} on :{} and loading weights...",
            first.runtime, first.internal_port
        );
        let sp = ui::new_timeline_spinner("Loading", base_msg, live_ui);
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

        // Requests must name the model the way the runtime itself names it; the mltools
        // alias is not one mlx-lm recognises and would be looked up as a repo id.
        let served_model = mltools::chat::discover_served_model(&client, first.internal_port)
            .await
            .unwrap_or_else(|| first.model_name.clone());

        let chat_res: Result<()> = tokio::select! {
            _ = tokio::signal::ctrl_c() => Ok(()),
            res = async {
                if let Some(user_prompt) = args.prompt {
                    let messages = vec![serde_json::json!({
                        "role": "user",
                        "content": user_prompt
                    })];
                    mltools::chat::stream_chat_turn(
                        &client,
                        first.internal_port,
                        &served_model,
                        &messages,
                        live_ui,
                        opts.json,
                    )
                    .await?;
                } else {
                    mltools::chat::run_interactive_chat(
                        &client,
                        first.internal_port,
                        &first.model_name,
                        &served_model,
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
    } else if opts.json {
        println!("{}", serde_json::to_string_pretty(&launched)?);
    } else if !opts.quiet {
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

    Ok(())
}

pub fn handle_ps(opts: OutputOpts) -> Result<()> {
    let mut store = InstanceStore::load()?;
    let live = store.refresh_live();
    store.save()?;

    if opts.json {
        println!("{}", serde_json::to_string_pretty(&live)?);
    } else if live.is_empty() {
        println!("No running model instances. Start one with `mltools run -d <model>`.");
    } else {
        let mut tbl = ui::new_table(
            &["Instance", "Model", "Runtime", "Profile", "PID", "Port"],
            opts.color,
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
    Ok(())
}

pub async fn handle_logs(name: String, lines: usize, follow: bool) -> Result<()> {
    let store = InstanceStore::load()?;
    let Some(inst) = store.instances.get(&name) else {
        bail!("Instance '{name}' not found. Run `mltools ps` to list active instances.");
    };
    if !inst.log_path.exists() {
        println!("(no logs yet at {})", inst.log_path.display());
        return Ok(());
    }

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
    Ok(())
}

pub fn handle_stop(name: Option<String>, all: bool, opts: OutputOpts) -> Result<()> {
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

    if opts.json {
        println!("{}", serde_json::json!({ "stopped": stopped }));
    } else if !opts.quiet {
        if stopped.is_empty() {
            println!("No matching running instances found.");
        } else {
            for s in stopped {
                ui::print_success(&format!("Stopped '{s}'"), opts.color);
            }
        }
    }
    Ok(())
}

pub async fn handle_serve(port: u16, opts: OutputOpts) -> Result<()> {
    if !opts.json && !opts.quiet {
        ui::print_success(
            &format!(
                "Single-port reverse proxy listening on http://0.0.0.0:{port} (routing by `model` field)"
            ),
            opts.color,
        );
    }
    run_proxy_server(port).await
}
