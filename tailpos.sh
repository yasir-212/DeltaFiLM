#!/bin/bash
cd /home/claude/work
bash build19.sh | tail -1
python3 - <<'PY'
import subprocess,re
n=int(subprocess.run(['pdfinfo','build_v19/main.pdf'],capture_output=True,text=True).stdout.split('Pages:')[1].split()[0])
for p in range(n-2,n+1):
    out=subprocess.run(['pdftotext','-bbox','-f',str(p),'-l',str(p),'build_v19/main.pdf','-'],capture_output=True,text=True).stdout
    items=re.findall(r'yMin="([\d.]+)" xMax="[\d.]+" yMax="([\d.]+)">([^<]*)</word>',out)
    for k,(a,b,w) in enumerate(items):
        if w=='Vitae':
            print(f'end of references: page {p}, y={b} (body ends ~705); free={705-float(b):.0f}pt; vitae needs ~215pt')
PY
