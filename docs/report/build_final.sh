#!/usr/bin/env bash
# Regenerate the final report's figures from results/ and build
# docs/report/291_Final_Report_Group26.pdf from final.tex.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
$PY -m analysis.final_figures --out docs/report/figures
cd docs/report
NAME=291_Final_Report_Group26
for _ in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error -jobname=$NAME final.tex > /dev/null; done
rm -f $NAME.aux $NAME.log $NAME.out
echo "docs/report/$NAME.pdf"
