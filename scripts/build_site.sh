#!/usr/bin/env bash
# Build the demo site into a folder (default: _site) that any static host can serve.
# Trains the baseline first if models/baseline does not exist yet.
set -euo pipefail

out="${1:-_site}"
cd "$(dirname "$0")/.."

if [[ ! -f models/baseline/manifest.json ]]; then
  ytfakenews train baseline --output-dir models/baseline
fi
ytfakenews export-web --model models/baseline --output-dir web/model

rm -rf "$out"
mkdir -p "$out/samples"
cp web/index.html web/style.css web/app.js web/engine.js web/i18n.js web/tv.js web/favicon.svg "$out/"
cp -r web/model "$out/model"
cp examples/transcript_local_news.txt "$out/samples/local_news.txt"
cp examples/transcript_sensational.txt "$out/samples/sensational.txt"
touch "$out/.nojekyll"
echo "Built the demo in $out"
