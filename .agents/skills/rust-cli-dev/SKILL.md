---
name: rust-cli-dev
description: Rust CLI and modern terminal UX development workflow for mltools. Use when adding or modifying CLI subcommands, terminal styling, live progress indicators, or running Rust build/lint/test checks.
---

# Rust CLI & Terminal UX Development (`mltools`)

## Command Structure Conventions (Docker / Ollama Style)
- Keep top-level subcommands short and familiar: `pull`, `run`, `ls`, `ps`, `show`, `logs`, `stop`, `rm`, `prune`, `serve`, `env`, `profile`, `recipe`.
- Use `clap` (derive API) with clear short/long flags (`-d`/`--detach`, `--name`, `--replicas`, `--profile`, `--json`, `--quiet`).
- Support `mltools run <hf://... | url | alias>` auto-pulling if the model is not yet registered locally.

## Colorful & Dynamic Terminal UX
- **Semantic colors**: Use consistent colors for status badges (green = ready/success, cyan = active/info, yellow = warning/fallback, red = error, dim = metadata/paths).
- **Live progress**:
  - Multi-step operations (`env`, `run`, `pull`) should render dynamic spinners with elapsed time and step checkmarks (`Loading cached env → Resolving recipe → Launching runtime → Ready`).
  - Downloads must show progress bar, transfer speed (`MB/s`), downloaded/total bytes, and ETA (e.g., via `indicatif`).
- **Scriptability**:
  - Automatically disable ANSI colors and spinners when `!stdout.is_terminal()`, when `NO_COLOR` is set, or when `--json` / `--quiet` is passed.
  - `--json` must emit clean, parseable JSON to `stdout` with no decorative text.

## Verification Checklist
Before completing any Rust code change:
1. `cargo fmt --check`
2. `cargo clippy --all-targets -- -D warnings`
3. `cargo test`
