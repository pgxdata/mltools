mod commands;

use anyhow::Result;
use clap::Parser;

use commands::OutputOpts;
use commands::config_cmd::{handle_env, handle_profile, handle_recipe};
use commands::model_cmd::{handle_ls, handle_prune, handle_pull, handle_rm, handle_show};
use commands::runtime_cmd::{
    RunArgs, handle_logs, handle_ps, handle_run, handle_serve, handle_stop,
};
use mltools::cli::{Cli, Commands};
use mltools::ui;

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let opts = OutputOpts {
        json: cli.json,
        quiet: cli.quiet,
        color: ui::use_color(cli.json, cli.quiet),
    };

    match cli.command {
        Commands::Env { action } => handle_env(action, opts),
        Commands::Profile { action } => handle_profile(action, opts),
        Commands::Recipe { action } => handle_recipe(action, opts),
        Commands::Pull {
            source,
            name,
            symlink,
        } => handle_pull(source, name, symlink, opts).await,
        Commands::Ls => handle_ls(opts),
        Commands::Show {
            model,
            profile,
            explain,
        } => handle_show(model, profile, explain, opts),
        Commands::Rm { name } => handle_rm(name, opts),
        Commands::Prune => handle_prune(opts),
        Commands::Run {
            model,
            prompt,
            detach,
            name,
            replicas,
            profile,
            context_size,
        } => {
            handle_run(
                RunArgs {
                    model,
                    prompt,
                    detach,
                    name,
                    replicas,
                    profile,
                    context_size,
                },
                opts,
            )
            .await
        }
        Commands::Ps => handle_ps(opts),
        Commands::Logs {
            name,
            lines,
            follow,
        } => handle_logs(name, lines, follow).await,
        Commands::Stop { name, all } => handle_stop(name, all, opts),
        Commands::Serve { port } => handle_serve(port, opts).await,
    }
}
