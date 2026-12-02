#!/usr/bin/env bash
# Regenerate the final report's figures from results/ and build docs/report/final.pdf.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
$PY -m analysis.final_figures --out docs/report/figures
cd docs/report
for _ in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error final.tex > /dev/null; done
rm -f final.aux final.log final.out
echo "docs/report/final.pdf"
