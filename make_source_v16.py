"""Collect the files used by main.tex into DeltaFiLM_CN_v16_source/ and zip it."""
import os, re, shutil, zipfile
SRC = '/home/claude/work/paper_v16'; NAME = 'DeltaFiLM_CN_v16_source'; DST = f'/home/claude/work/{NAME}'
shutil.rmtree(DST, ignore_errors=True); os.makedirs(DST)
used = set(['main.tex', 'refs.bib', 'elsarticle.cls', 'elsarticle-num.bst'])
todo = ['main.tex']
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
shutil.copy('/home/claude/work/build_v16/main.bbl', os.path.join(DST, 'main.bbl'))
open(os.path.join(DST, 'README.txt'), 'w').write(
    'DeltaFiLM (Computer Networks submission, v16) - LaTeX source.\n'
    'Build: pdflatex main; bibtex main; pdflatex main; pdflatex main.\n'
    'Single self-contained manuscript: proofs, implementation details and the external-validation protocol are Appendices A and B.\n')
z = f'/home/claude/work/deliver_v16/{NAME}.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(DST):
        for fn in files:
            p = os.path.join(root, fn); zf.write(p, os.path.relpath(p, os.path.dirname(DST)))
print(len(used), 'files ->', z)
