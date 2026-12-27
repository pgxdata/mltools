---
name: profile-recipe-authoring
description: Authoring and validating HardwareProfile and ModelRecipe YAML configurations for mltools. Use when adding new hardware profiles, writing model recipes, updating tier keywords, or debugging parameter resolution.
---

# Profile & Recipe Authoring (`mltools`)

## 3-Layer Separation Rules
1. **HardwareProfile** (`profiles/hardware/<id>.yaml`): Host specs, `detect` rules, `runtime_preference`, and baseline `defaults.<runtime>`.
2. **ModelRecipe** (`profiles/recipes/<id>.yaml`): Optional model-specific `model_defaults` and `overrides.by_tier` / `overrides.by_profile`.
3. **Deep Merge Precedence**:
   `HardwareProfile.defaults` → `Heuristic Planner` → `ModelRecipe.by_tier` → `ModelRecipe.by_profile` → `CLI Overrides`

## Required Naming Conventions
- Always use unified parameter names: `gpu_layers` and `context_size` (never `n_gpu_layers` or `n_ctx`).
- `metadata.id` must match `^[a-z0-9][a-z0-9-]*$` (for profiles) or `^[a-z0-9][a-z0-9._-]*$` (for recipes).
- `metadata.tier` and `overrides.by_tier` keys must use standard tier keywords:
  - `cpu-only`
  - `vram-8g`, `vram-12g`, `vram-16g`, `vram-24g`, `vram-32g`, `vram-48g`, `vram-80g`, `vram-141g`, `vram-192g`
  - `unified-32g`, `unified-64g`, `unified-128g`, `unified-256g`
  - `multi-gpu`
- Supported runtime names: `llama.cpp`, `ollama`, `vllm`, `sglang`, `trtllm`, `mlx-lm`, `transformers`.

## Authoring Principles
- **Heuristic-First**: Only add a `ModelRecipe` when a model needs special handling (e.g., `tool_call_parser`, MoE tuning, FP8/NVFP4 quantization, or known KV cache tuning).
- **Minimal Overrides**: In `by_profile` and `by_tier`, only specify keys that differ from `HardwareProfile.defaults`; unchanged keys are inherited automatically via Deep Merge.
- **Validation**: Always verify new YAML files parse cleanly against the Rust structs and pass `cargo test` (and `mltools profile validate` once implemented).
