#!/bin/bash
# build main + supplement in build_v8 (copy of paper_v8)
cd /home/claude/work; rm -rf build_v8 && cp -r paper_v8 build_v8 && cd build_v8
for i in 1 2; do pdflatex -interaction=nonstopmode supplement.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; done
bibtex main >/dev/null; bibtex supplement >/dev/null
for i in 1 2; do pdflatex -interaction=nonstopmode supplement.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; done
echo "main $(pdfinfo main.pdf | grep Pages | awk '{print $2}') pages, $(grep -c '^! ' main.log) errors, $(grep -c 'undefined' main.log) undef; supp $(pdfinfo supplement.pdf | grep Pages | awk '{print $2}') pages, $(grep -c '^! ' supplement.log) errors, $(grep -c 'undefined' supplement.log) undef"
