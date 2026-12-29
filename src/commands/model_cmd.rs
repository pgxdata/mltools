use anyhow::{Result, bail};

use mltools::config::profile::ParamMap;
use mltools::config::{load_profiles, load_recipes};
use mltools::env::CachedEnvironment;
use mltools::planner::{find_matching_recipe, resolve_plan};
use mltools::registry::ModelRegistry;
use mltools::runtime::build_launch_command;
use mltools::source::pull_model;
use mltools::ui;

use super::{OutputOpts, format_bytes};

pub async fn handle_pull(
    source: String,
    name: Option<String>,
    symlink: bool,
    opts: OutputOpts,
) -> Result<()> {
    let meta = pull_model(&source, name.as_deref(), symlink, opts.color).await?;
    if opts.json {
        println!("{}", serde_json::to_string_pretty(&meta)?);
    } else if !opts.quiet {
        ui::print_success(
            &format!(
                "Registered '{}' ({}, {})",
                meta.name,
                meta.format,
                format_bytes(meta.size_bytes)
            ),
            opts.color,
        );
    }
    Ok(())
}

pub fn handle_ls(opts: OutputOpts) -> Result<()> {
    let reg = ModelRegistry::load()?;
    let models = reg.list();
    if opts.json {
        println!("{}", serde_json::to_string_pretty(&models)?);
    } else if models.is_empty() {
        println!("No models registered yet. Try `mltools pull <source>`.");
    } else {
        let mut tbl = ui::new_table(
            &["Name", "Format", "Size", "Arch", "Quant", "Source"],
            opts.color,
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
    Ok(())
}

pub fn handle_show(
    model: String,
    profile: Option<String>,
    explain: bool,
    opts: OutputOpts,
) -> Result<()> {
    let reg = ModelRegistry::load()?;
    let Some(meta) = reg.get_flexible(&model) else {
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
    let launch = build_launch_command(&plan, &meta.local_path, 18080, env.binary_for(plan.runtime));

    if opts.json {
        println!(
            "{}",
            serde_json::json!({
                "model": meta,
                "plan": plan,
                "command": format!("{} {}", launch.program, launch.args.join(" ")),
            })
        );
        return Ok(());
    }

    ui::print_header(&format!("Model: {}", meta.name), opts.color);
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
        opts.color,
    );
    let headers: &[&str] = if explain {
        &["Parameter", "Value", "Source Layer"]
    } else {
        &["Parameter", "Value"]
    };
    let mut tbl = ui::new_table(headers, opts.color);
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
    Ok(())
}

pub fn handle_rm(name: String, opts: OutputOpts) -> Result<()> {
    let mut reg = ModelRegistry::load()?;
    let removed = reg.remove_flexible(&name)?;
    reg.save()?;
    if opts.json {
        println!("{}", serde_json::to_string_pretty(&removed)?);
    } else if !opts.quiet {
        ui::print_success(&format!("Removed model '{}'", removed.name), opts.color);
    }
    Ok(())
}

pub fn handle_prune(opts: OutputOpts) -> Result<()> {
    let freed = ModelRegistry::prune_tmp()?;
    if opts.json {
        println!("{}", serde_json::json!({ "freed_bytes": freed }));
    } else if !opts.quiet {
        ui::print_success(
            &format!("Pruned temporary cache ({})", format_bytes(freed)),
            opts.color,
        );
    }
    Ok(())
}
