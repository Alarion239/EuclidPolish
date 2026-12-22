#!/bin/sh
# Build preview.pdf (one figure per page) and preview.slots (every picture slot: file|width cm|height cm|found or empty|content).
set -e
cd "$(dirname "$0")"
export TEXINPUTS=".:../../paper/src:"
pdflatex -interaction=nonstopmode -halt-on-error preview.tex > /dev/null
pdflatex -interaction=nonstopmode -halt-on-error preview.tex > /dev/null
rm -f preview.aux preview.out preview.log
echo "slots still empty: $(grep -c '|empty|' preview.slots || true) of $(grep -c '|' preview.slots)"
