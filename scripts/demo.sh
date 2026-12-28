#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

export MLTOOLS_HOME="$TMP_DIR/mltools_home"

step() {
  printf '\n\033[1;36m==> %s\033[0m\n' "$1"
}

step "1. Building mltools binary"
cargo build --quiet --manifest-path "$REPO_ROOT/Cargo.toml"
BIN="$REPO_ROOT/target/debug/mltools"

step "2. Listing & validating built-in Hardware Profiles and Model Recipes"
"$BIN" profile ls
"$BIN" profile validate
"$BIN" recipe ls

step "3. Inspecting & refreshing cached host environment"
"$BIN" env show
"$BIN" env refresh

step "4. Switching active profile & scaffolding a custom profile"
"$BIN" profile use dgx-spark
"$BIN" profile init my-custom-gpu
"$BIN" profile validate

step "5. Creating sample local models (GGUF v3 header + Safetensors dir)"
# Create a minimal valid GGUF v3 file with architecture=qwen2, block_count=28, context_length=32768
python3 - "$TMP_DIR/qwen2.5-7b-q4_k_m.gguf" <<'PY'
import struct, sys
def w_str(b, s):
    data = s.encode()
    b.extend(struct.pack("<Q", len(data)))
    b.extend(data)
buf = bytearray(b"GGUF")
buf.extend(struct.pack("<IQQ", 3, 0, 3))
w_str(buf, "general.architecture"); buf.extend(struct.pack("<I", 8)); w_str(buf, "qwen2")
w_str(buf, "qwen2.block_count");    buf.extend(struct.pack("<II", 4, 28))
w_str(buf, "qwen2.context_length"); buf.extend(struct.pack("<II", 4, 32768))
with open(sys.argv[1], "wb") as f:
    f.write(buf)
PY

mkdir -p "$TMP_DIR/llama-3.1-8b-instruct"
echo "dummy-safetensors-weights" > "$TMP_DIR/llama-3.1-8b-instruct/model.safetensors"
cat > "$TMP_DIR/llama-3.1-8b-instruct/config.json" <<'JSON'
{
  "model_type": "llama",
  "num_hidden_layers": 32,
  "max_position_embeddings": 131072
}
JSON

step "6. Pulling (registering) local models & listing registry"
"$BIN" pull "$TMP_DIR/qwen2.5-7b-q4_k_m.gguf" --name qwen7b --symlink
"$BIN" pull "$TMP_DIR/llama-3.1-8b-instruct" --name llama8b --symlink
"$BIN" ls

step "7. Inspecting resolved execution plans (--explain)"
"$BIN" show qwen7b --profile dgx-spark --explain
"$BIN" show llama8b --profile h100-80g --explain

step "8. Scaffolding a custom ModelRecipe from a registered model"
"$BIN" recipe init llama8b

step "9. Checking running instances (ps), removing models (rm), and pruning cache (prune)"
"$BIN" ps
"$BIN" rm qwen7b
"$BIN" rm llama8b
"$BIN" prune

printf '\n\033[1;32m✓ Demo completed successfully!\033[0m\n'
