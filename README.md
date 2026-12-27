# mltools

**Run any AI model, from any source, at optimal speed — with zero configuration.**

`mltools` is a fast, single-binary **Rust** CLI for downloading, managing, and running AI models (GGUF & Safetensors) from Hugging Face, direct web URLs, or local files. It automatically matches your hardware environment to the best installed inference runtime and optimal parameters, and exposes multiple running models behind a single unified port.

---

## Key Features

- **Multi-Source Model Loading**: Pull models from Hugging Face (`hf://...`), direct HTTP/HTTPS URLs (with resume & checksum verification), or register local files/directories (`--symlink`).
- **First-Class GGUF & Safetensors Support**: Automatically extracts model metadata (architecture, parameter count, layers, quantization, context length) directly from model files.
- **Zero-Config Hardware-Optimal Execution**: Uses a **3-layer configuration** (`Hardware Profile` + `Model Metadata` + optional `Model Recipe`) with a heuristic fallback so you never have to hand-tune GPU layers, context sizes, or KV cache flags.
- **Heterogeneous Runtime Support (No Auto-Install)**: Detects already-installed runtimes on your machine — **`llama.cpp`**, **`ollama`**, **`vLLM`**, **`SGLang`**, **`TensorRT-LLM` (`trtllm`)**, and **`mlx-lm`** — caches the environment once, and refreshes on demand (`mltools env refresh`).
- **Single-Port Reverse Proxy**: Run multiple different models (or multiple replicas of the same model) across different runtimes simultaneously, and access all of them through a single port (`mltools serve --port 8080`).
- **Modern Docker / Ollama-Style CLI**: Familiar commands (`pull`, `run`, `ls`, `ps`, `show`, `stop`, `rm`, `serve`) with colorful structured output and live, dynamic progress indicators.

---

## Quick Start

```bash
# 1. Inspect detected hardware profile & installed runtimes (cached locally)
mltools env show
mltools env refresh

# 2. Pull models from Hugging Face, Web URL, or local path
mltools pull hf://Qwen/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf --name qwen7b
mltools pull hf://meta-llama/Llama-3.1-8B-Instruct --name llama8b
mltools pull https://example.com/models/custom.gguf --name custom

# 3. Run immediately with zero config (auto-selects runtime & optimal params)
mltools run qwen7b "Hello, introduce yourself."

# 4. Run multiple models across different runtimes behind one port
mltools serve --port 8080
mltools run -d qwen7b          # GGUF → llama.cpp
mltools run -d llama8b         # Safetensors → vLLM / SGLang / TensorRT-LLM

# 5. Run multiple instances (replicas) of the same model
mltools run -d qwen7b --replicas 2

# 6. Manage models & running instances
mltools ls                     # List registered models
mltools ps                     # List running instances & resource usage
mltools show qwen7b --explain  # Inspect metadata & parameter resolution trace
mltools stop --all             # Stop all running instances
mltools rm custom              # Remove a registered model
```

---

## Architecture

`mltools` separates configuration into three clean layers merged in deterministic order:

```text
HardwareProfile.defaults  →  Heuristic Planner  →  ModelRecipe (by_tier / by_profile)  →  CLI Overrides
```

- **Hardware Profiles** (`dgx-spark`, `h100-80g`, `rtx-5090`, `rtx-4090`, `apple-m4-max-128g`, etc.): Define host memory, backends, precisions, and runtime defaults.
- **Model Metadata**: Auto-parsed from GGUF headers or `config.json` / Safetensors headers.
- **Model Recipes** *(optional)*: Provide model-specific tuning overrides per hardware tier or profile.

---

## Status

`mltools` is currently in active design and early Rust implementation (Phase 1: LLM text generation).

---

## License

See [LICENSE](./LICENSE) for details.
