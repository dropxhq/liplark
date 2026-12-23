#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p .models
rev=91f85db4dcb8f7036d662e1538ce7c8a9c8a7804
if [ ! -d .models/cnv/.git ]; then
  git clone https://github.com/DataoceanAI/CNVSRC2023Baseline .models/cnv
fi
git -C .models/cnv checkout --detach "$rev"
digest=2bb457b96935efb8505c2386e64f61f1f55293d70de311a61fd35210a5ecfd85
check() { echo "$digest  $1" | shasum -a 256 -c -; }
dst=.models/cnv-multi.pth
if [ -f "$dst" ] && check "$dst"; then exit 0; fi
tmp=$(mktemp ".models/download.XXXXXX")
trap 'rm -f "$tmp"' EXIT
curl -fL --retry 2 https://www.modelscope.cn/models/speechoceanadmin/CNVSRC2023Baseline/resolve/master/model_avg_last5_cncvs_cnvsrc-multi.pth -o "$tmp"
check "$tmp"
mv "$tmp" "$dst"
