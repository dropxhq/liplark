#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
MODEL_DIR="${LIPLARK_MODELS:-$HOME/workspace/models/LipLark/runtime}"
# Retain a pre-existing repository-local model cache until it is explicitly migrated.
if [ -d .models ] && [ ! -L .models ] && [ -z "${LIPLARK_MODELS:-}" ]; then MODEL_DIR="$PWD/.models"; fi
mkdir -p "$MODEL_DIR"
if [ ! -e .models ] && [ ! -L .models ]; then ln -s "$MODEL_DIR" .models; fi
rev=91f85db4dcb8f7036d662e1538ce7c8a9c8a7804
if [ ! -d "$MODEL_DIR/cnv/.git" ]; then
  git clone https://github.com/DataoceanAI/CNVSRC2023Baseline "$MODEL_DIR/cnv"
fi
git -C "$MODEL_DIR/cnv" checkout --detach "$rev"
digest=2bb457b96935efb8505c2386e64f61f1f55293d70de311a61fd35210a5ecfd85
check() { echo "$digest  $1" | shasum -a 256 -c -; }
dst="$MODEL_DIR/cnv-multi.pth"
if [ -f "$dst" ] && check "$dst"; then exit 0; fi
tmp=$(mktemp "$MODEL_DIR/download.XXXXXX")
trap 'rm -f "$tmp"' EXIT
curl -fL --retry 2 https://www.modelscope.cn/models/speechoceanadmin/CNVSRC2023Baseline/resolve/master/model_avg_last5_cncvs_cnvsrc-multi.pth -o "$tmp"
check "$tmp"
mv "$tmp" "$dst"
