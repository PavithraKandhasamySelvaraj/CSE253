#!/usr/bin/env bash
# P5 setup on Apple Silicon (MLX). Run from the repo root:  bash Paper_5/src/setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CACHE="${P5_CACHE:-$ROOT/.p5_cache}"
cd "$ROOT"

# 1. Python env (MLX, scikit-learn, local judge client)
[ -d .venv ] || uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r Paper_5/src/requirements.txt

# 2. TalkTuner code + released conversations, pinned commit
if [ ! -d external/talktuner ]; then
  git clone https://github.com/yc015/TalkTuner-chatbot-llm-dashboard.git external/talktuner
fi
git -C external/talktuner checkout -q a038084322eff1e01827d830bd542f8d6efcfd5e

# 3. Unzip each dataset zip into ITS OWN folder (file names collide across zips)
mkdir -p "$CACHE/data"
for z in external/talktuner/data/dataset/*.zip; do
  b="$(basename "$z" .zip)"
  [ -d "$CACHE/data/$b" ] || { mkdir -p "$CACHE/data/$b"; unzip -q -o "$z" -d "$CACHE/data/$b"; }
done

# 4. Weights (MLX quantized; bf16 does not fit 16 GB)
.venv/bin/hf download mlx-community/llama2-13b-qnt4bit --revision 02e61fe8846d8b9c94d658227410ab98af56b063
.venv/bin/hf download mlx-community/Meta-Llama-3.1-8B-Instruct-8bit --revision 142d428004044c37c441272c91316251d9aecc58
.venv/bin/hf download mlx-community/gemma-2-9b-it-4bit

# 5. Clean local folder for Llama-2-13B-chat: only the complete sharded weights (the repo also carries a stray
#    partial model.safetensors that mlx_lm would glob in and mix with the shards).
SNAP="$(.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('mlx-community/llama2-13b-qnt4bit', revision='02e61fe8846d8b9c94d658227410ab98af56b063'))")"
D="$CACHE/models/llama2-13b-chat-4bit"; mkdir -p "$D"
for f in config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors model.safetensors.index.json \
         special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json; do
  ln -sf "$SNAP/$f" "$D/$f"
done
echo "setup done"
