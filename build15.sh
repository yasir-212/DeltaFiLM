#!/bin/bash
# build main + supplement in build_v15 (copy of paper_v15)
cd /home/claude/work; rm -rf build_v15 && cp -r paper_v15 build_v15 && cd build_v15
for i in 1 2 3; do pdflatex -interaction=nonstopmode main.tex >/dev/null; done
bibtex main >/dev/null
for i in 1 2 3; do pdflatex -interaction=nonstopmode main.tex >/dev/null; done
echo "main $(pdfinfo main.pdf | grep Pages | awk '{print $2}') pages, $(grep -c '^! ' main.log) errors, $(grep -c 'undefined' main.log) undef"
