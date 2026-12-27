---
name: runtime-adapter-dev
description: Implementing and maintaining external inference runtime adapters (llama.cpp, ollama, vllm, sglang, trtllm, mlx-lm) in mltools. Use when adding a new runtime, mapping unified parameters to CLI flags, or integrating with the single-port reverse proxy.
---

# Runtime Adapter Development (`mltools`)

## Core Policy
- **No Auto-Install**: Adapters only detect and invoke already-installed binaries on the host (`PATH` or configured paths). Detection results are cached in the local environment config and updated via `mltools env refresh`.
- **Single-Port Proxy Integration**: Each launched model instance binds to an ephemeral/managed internal localhost port and registers its `(model_alias, instance_id, internal_port, health_url)` with the single-port reverse proxy.

## Adapter Trait Responsibilities
Every runtime adapter must implement:
1. **Detection (`detect`)**: Probe binary existence and version (e.g., `llama-server --version`, `ollama --version`, `vllm --version`, `python -m sglang.launch_server --help`, `trtllm-serve --version`, `mlx_lm.server --help`).
2. **Command Translation (`build_command`)**: Translate unified `mltools` params into runtime-specific CLI args and env vars:
   - `llama.cpp`: `gpu_layers` → `-ngl`, `context_size` → `-c`, `flash_attn` → `-fa`, `kv_cache_type` → `-ctk`/`-ctv`
   - `vllm`: `context_size` → `--max-model-len`, `gpu_memory_utilization` → `--gpu-memory-utilization`, `tensor_parallel_size` → `--tensor-parallel-size`
   - `sglang`: `context_size` → `--context-length`, `mem_fraction_static` → `--mem-fraction-static`, `tp_size` → `--tp`, `attention_backend` → `--attention-backend`
   - `trtllm`: `context_size` → `--max_seq_len`, `backend` → `--backend`, `tp_size` → `--tp_size`, `pp_size` → `--pp_size`
   - `ollama`: `gpu_layers` → `num_gpu`, `context_size` → `num_ctx`, `flash_attention` → `OLLAMA_FLASH_ATTENTION`
3. **Health Check & Graceful Shutdown**: Poll the runtime's health/models endpoint until ready, stream startup logs on failure, and send `SIGTERM` (with timeout fallback to `SIGKILL`) on `stop`.
4. **Unit Tests**: Always add unit tests verifying `build_command` flag generation for each supported parameter and fallback behavior.
