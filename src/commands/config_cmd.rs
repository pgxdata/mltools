use anyhow::{Result, bail};

use mltools::cli::{EnvAction, ProfileAction, RecipeAction};
use mltools::config::{load_profiles, load_recipes};
use mltools::env::CachedEnvironment;
use mltools::registry::ModelRegistry;
use mltools::ui;

use super::OutputOpts;

pub fn handle_env(action: EnvAction, opts: OutputOpts) -> Result<()> {
    let profiles = load_profiles()?;
    let env = match action {
        EnvAction::Show => CachedEnvironment::load_or_detect(&profiles)?,
        EnvAction::Refresh => {
            let sp = ui::new_spinner(
                "Probing host hardware and installed runtimes...",
                opts.color,
            );
            let refreshed = CachedEnvironment::refresh(&profiles)?;
            sp.finish_and_clear();
            if !opts.json && !opts.quiet {
                ui::print_success(
                    &format!(
                        "Environment cache updated ({})",
                        CachedEnvironment::cache_path().display()
                    ),
                    opts.color,
                );
            }
            refreshed
        }
    };

    if opts.json {
        println!("{}", serde_json::to_string_pretty(&env)?);
        return Ok(());
    }

    ui::print_header("Host Environment (Cached)", opts.color);
    println!("  OS / Arch       : {} / {}", env.os, env.arch);
    println!("  CPU Cores       : {}", env.cpu_cores);
    println!("  Active Profile  : {}", env.active_profile_id);
    println!("  Detected At     : {}", env.detected_at.to_rfc3339());

    ui::print_header("Detected GPUs", opts.color);
    if env.gpus.is_empty() {
        println!("  (none — using CPU fallback)");
    } else {
        let mut tbl = ui::new_table(&["Vendor", "Name", "VRAM (GB)"], opts.color);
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

    ui::print_header("Installed Runtimes", opts.color);
    if env.installed_runtimes.is_empty() {
        println!(
            "  (none detected on PATH — install llama-server, ollama, vllm, sglang, or trtllm-serve)"
        );
    } else {
        let mut tbl = ui::new_table(&["Runtime", "Binary", "Version"], opts.color);
        for rt in env.installed_runtimes.values() {
            tbl.add_row(vec![
                rt.kind.to_string(),
                rt.binary_path.display().to_string(),
                rt.version.clone().unwrap_or_else(|| "-".into()),
            ]);
        }
        println!("{tbl}");
    }
    Ok(())
}

pub fn handle_profile(action: ProfileAction, opts: OutputOpts) -> Result<()> {
    match action {
        ProfileAction::Ls => {
            let profiles = load_profiles()?;
            if opts.json {
                let list: Vec<_> = profiles.values().collect();
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                let mut tbl = ui::new_table(
                    &["Profile ID", "Name", "Tier", "Memory", "Backends"],
                    opts.color,
                );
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
            if opts.json {
                println!("{}", serde_json::json!({ "active_profile_id": id }));
            } else if !opts.quiet {
                ui::print_success(
                    &format!("Active hardware profile set to '{id}'"),
                    opts.color,
                );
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

            // Only NVIDIA GPUs map onto the CUDA backends this tool drives. Apple
            // Silicon shares the unified memory pool through Metal; anything else
            // (an AMD or Intel Mac GPU, for instance) has no matching backend yet, so
            // it drafts as CPU-only rather than emitting a profile that cannot run.
            let gpu_vendor = env.gpus.first().map(|g| g.vendor.as_str());
            let is_apple = gpu_vendor.is_some_and(|v| v.eq_ignore_ascii_case("apple"));
            let is_nvidia = gpu_vendor.is_some_and(|v| v.eq_ignore_ascii_case("nvidia"));

            let (mem_type, total_gb, tier, gpu_count, backends) = if is_apple {
                let total = mltools::env::detect_system_memory_gb().unwrap_or(16.0);
                let t = if total >= 200.0 {
                    "unified-256g"
                } else if total >= 100.0 {
                    "unified-128g"
                } else if total >= 56.0 {
                    "unified-64g"
                } else {
                    "unified-32g"
                };
                ("unified", total, t, env.gpus.len(), "[metal, cpu]")
            } else if is_nvidia {
                let vram = env.gpus[0].vram_gb.unwrap_or(24.0);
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
            if opts.json {
                println!(
                    "{}",
                    serde_json::json!({ "created": dest.display().to_string() })
                );
            } else {
                ui::print_success(
                    &format!("Created draft HardwareProfile at {}", dest.display()),
                    opts.color,
                );
            }
        }
        ProfileAction::Validate => {
            let profiles = load_profiles()?;
            let recipes = load_recipes()?;
            if opts.json {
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
                    opts.color,
                );
            }
        }
    }
    Ok(())
}

pub fn handle_recipe(action: RecipeAction, opts: OutputOpts) -> Result<()> {
    match action {
        RecipeAction::Ls => {
            let recipes = load_recipes()?;
            if opts.json {
                let list: Vec<_> = recipes.values().collect();
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                let mut tbl = ui::new_table(&["Recipe ID", "Family", "Description"], opts.color);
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
            if opts.json {
                println!(
                    "{}",
                    serde_json::json!({ "created": dest.display().to_string() })
                );
            } else {
                ui::print_success(
                    &format!("Created draft ModelRecipe at {}", dest.display()),
                    opts.color,
                );
            }
        }
    }
    Ok(())
}
