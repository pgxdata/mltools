use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "mltools",
    version,
    about = "Run any AI model, from any source, at optimal speed — with zero configuration."
)]
pub struct Cli {
    /// Emit machine-readable JSON output
    #[arg(long, global = true)]
    pub json: bool,

    /// Suppress decorative output
    #[arg(short, long, global = true)]
    pub quiet: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Inspect or refresh cached host hardware & installed runtimes
    Env {
        #[command(subcommand)]
        action: EnvAction,
    },

    /// Manage hardware profiles
    Profile {
        #[command(subcommand)]
        action: ProfileAction,
    },

    /// Manage model recipes
    Recipe {
        #[command(subcommand)]
        action: RecipeAction,
    },

    /// Pull or register a model from Hugging Face, Web URL, or local path
    Pull {
        /// Source URI (hf://..., https://..., or local path)
        source: String,
        /// Optional alias for the model
        #[arg(long)]
        name: Option<String>,
        /// Register local path as symlink instead of copying
        #[arg(long)]
        symlink: bool,
    },

    /// Run a model (auto-pulls if missing)
    Run {
        /// Model alias or source URI
        model: String,
        /// Optional one-shot prompt
        prompt: Option<String>,
        /// Run in background (detached)
        #[arg(short, long)]
        detach: bool,
        /// Instance alias name
        #[arg(long)]
        name: Option<String>,
        /// Number of replicas to launch
        #[arg(long, default_value_t = 1)]
        replicas: u32,
        /// Override hardware profile ID
        #[arg(long)]
        profile: Option<String>,
        /// Override context size
        #[arg(long)]
        context_size: Option<u32>,
    },

    /// List registered local model images
    #[command(alias = "list")]
    Ls,

    /// List currently running model instances
    Ps,

    /// View logs of a running model instance
    Logs {
        /// Instance name
        name: String,
        /// Number of trailing lines to show
        #[arg(short = 'n', long, default_value_t = 50)]
        lines: usize,
        /// Follow log output live
        #[arg(short = 'f', long)]
        follow: bool,
    },

    /// Show detailed model metadata and resolved execution plan
    #[command(alias = "inspect")]
    Show {
        /// Model alias
        model: String,
        /// Preview plan for a specific hardware profile
        #[arg(long)]
        profile: Option<String>,
        /// Show parameter provenance (which config layer set each value)
        #[arg(long)]
        explain: bool,
    },

    /// Start the single-port reverse-proxy / port-forwarding daemon
    Serve {
        /// Unified listening port
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
    },

    /// Stop running model instance(s)
    Stop {
        /// Instance name to stop
        name: Option<String>,
        /// Stop all running instances
        #[arg(long)]
        all: bool,
    },

    /// Remove a registered model image
    Rm {
        /// Model alias to remove
        name: String,
    },

    /// Clean up interrupted downloads and unused caches
    Prune,
}

#[derive(Debug, Subcommand)]
pub enum EnvAction {
    /// Display cached hardware profile and installed runtimes
    Show,
    /// Re-detect host hardware and installed runtimes and update cache
    Refresh,
}

#[derive(Debug, Subcommand)]
pub enum ProfileAction {
    /// List all available hardware profiles (built-in + custom)
    Ls,
    /// Set the active hardware profile in the cached environment
    Use {
        /// Profile ID to activate (e.g., dgx-spark, rtx-4090)
        id: String,
    },
    /// Generate a draft HardwareProfile YAML from the current host hardware
    Init {
        /// New profile ID (e.g., my-rtx-4090)
        id: String,
    },
    /// Validate all hardware profiles and model recipes
    Validate,
}

#[derive(Debug, Subcommand)]
pub enum RecipeAction {
    /// List all available model recipes (built-in + custom)
    Ls,
    /// Generate a draft ModelRecipe YAML from a registered local model
    Init {
        /// Registered model alias
        model: String,
    },
}
