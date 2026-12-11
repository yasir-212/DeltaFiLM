"""Collect the files used by main.tex and supplement.tex into DeltaFiLM_CN_v11_source/ and zip it."""
import os, re, shutil, zipfile
SRC = '/home/claude/work/paper_v8'; NAME = 'DeltaFiLM_CN_v11_source'; DST = f'/home/claude/work/{NAME}'
shutil.rmtree(DST, ignore_errors=True); os.makedirs(DST)
used = set(['main.tex', 'supplement.tex', 'refs.bib', 'elsarticle.cls', 'elsarticle-num.bst'])
todo = ['main.tex', 'supplement.tex']
while todo:
    f = todo.pop()
    txt = open(os.path.join(SRC, f)).read()
    txt = re.sub(r'(?<!\\)%.*', '', txt)
    for m in re.findall(r'\\(?:input|include)\{([^}]+)\}', txt):
        p = m if m.endswith('.tex') else m + '.tex'
        if os.path.isfile(os.path.join(SRC, p)) and p not in used:
            used.add(p); todo.append(p)
    for m in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', txt):
        used.add(m)
for f in sorted(used):
    os.makedirs(os.path.dirname(os.path.join(DST, f)) or DST, exist_ok=True)
    shutil.copy(os.path.join(SRC, f), os.path.join(DST, f))
open(os.path.join(DST, 'README.txt'), 'w').write(
    'DeltaFiLM (Computer Networks submission, v11) - LaTeX source.\n'
    'Build: pdflatex main; pdflatex supplement; bibtex main; bibtex supplement; then pdflatex main and supplement twice each.\n'
    'main.tex and supplement.tex cross-reference each other through xr-hyper (prefixes M- and S-).\n')
z = f'/home/claude/work/deliver_v11/{NAME}.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(DST):
        for fn in files:
            p = os.path.join(root, fn); zf.write(p, os.path.relpath(p, os.path.dirname(DST)))
print(len(used), 'files ->', z)
