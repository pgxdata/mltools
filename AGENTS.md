# AGENTS.md — mltools Project Guidelines

## Project Overview

**mltools** is a single-binary **Rust** CLI for effortlessly downloading, managing, and running AI models from diverse sources (Hugging Face, direct web URLs, local files) with **Zero-Config hardware-optimal execution** and **single-port reverse-proxy forwarding** across heterogeneous inference runtimes.

- **Phase 1 Scope**: LLM text generation (first-class **GGUF** and **Safetensors** support).
- **Interface**: CLI-only (Docker/Ollama-style commands) + Single-Port Port-Forwarding / Reverse Proxy (do **not** re-implement a custom OpenAI API server; transparently forward requests to backend runtimes).

---

## Core Architecture Rules

### 1. 3-Layer Configuration Separation
Always preserve the 3-layer separation:
1. **Hardware Profile** (`profiles/hardware/*.yaml`): Host specs, auto-detection rules, runtime preferences, and baseline `defaults.<runtime>`.
2. **Model Metadata**: Auto-extracted from model files (GGUF headers, `config.json`, Safetensors headers).
3. **Model Recipe** (`profiles/recipes/*.yaml`): Optional model-specific defaults and `overrides.by_tier` / `overrides.by_profile`.

**Merge Precedence (lowest → highest)**:
`HardwareProfile.defaults` → `Heuristic Planner` → `ModelRecipe.by_tier` → `ModelRecipe.by_profile` → `CLI / Env Overrides`

- **Heuristic-First, Recipe-Optional**: Any model must run cleanly without a recipe.
- **Unified Parameter Names**: Use `gpu_layers` and `context_size` (never `n_gpu_layers` or `n_ctx`) in configs and CLI; runtime adapters translate these to runtime-specific flags.

### 2. Runtime & Environment Policy
- **No Auto-Install**: Never auto-install inference runtimes. Detect already-installed runtimes (`llama-server`, `ollama`, `vllm`, `sglang`, `trtllm-serve`, `mlx-lm`) and host hardware once, cache the result in local config, and update only on explicit `mltools env refresh`.
- **Single-Port Proxy**: When multiple models or replicas run on internal ports across different runtimes, `mltools serve` routes incoming requests on a single port by `model` name (with round-robin for replicas).

### 3. CLI & Terminal UX Standards
- Follow Docker/Ollama command conventions: `pull`, `run`, `ls`, `ps`, `show`, `logs`, `stop`, `rm`, `prune`, `serve`, `env`, `profile`, `recipe`.
- Provide colorful, structured output (tables, badges, semantic colors) and dynamic live progress (spinners, elapsed time, multi-step checklists, download speed/ETA bars).
- Always respect `NO_COLOR`, non-TTY stdout (pipes), `--json`, and `--quiet` for scriptability.

---

## Rust Coding & Quality Standards

- **Formatting & Linting**: Run `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` before finishing any code change.
- **Testing**: Run `cargo test` and add unit tests for config parsing, Deep Merge resolution, heuristic planning, and runtime command generation.
- **Error Handling**: Use `thiserror` for library/domain errors and `anyhow` for CLI top-level errors with actionable user-facing messages.
- **Async & HTTP**: Use `tokio` + `reqwest` (streaming downloads with resume & SHA-256 verification) and `hyper` / `axum` for the lightweight single-port reverse proxy.
- **Security**: Never hardcode or log tokens (e.g., `HF_TOKEN`). Warn on unsafe pickle-based model files (`.bin`/`.pt`).

---

## Project Skills

Workspace skills live in `.agents/skills/` and are automatically discovered:
- `rust-cli-dev`: Rust CLI, terminal UX, and verification workflow.
- `profile-recipe-authoring`: Writing and validating `HardwareProfile` and `ModelRecipe` YAML configs.
- `runtime-adapter-dev`: Implementing and testing external runtime adapters (`llama.cpp`, `ollama`, `vllm`, `sglang`, `trtllm`, `mlx-lm`).
