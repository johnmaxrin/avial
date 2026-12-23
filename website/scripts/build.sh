#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/package-source.py
zola build --force
for file in index.html 404.html site.js style.css favicon.ico favicon.png robots.txt sitemap.xml dhir-zola-source.zip; do
  cp "public/$file" "../$file"
done
mkdir -p ../fonts
cp public/fonts/*.woff2 public/fonts/*.txt ../fonts/
mkdir -p ../contributors
cp public/contributors/* ../contributors/
touch ../.nojekyll
