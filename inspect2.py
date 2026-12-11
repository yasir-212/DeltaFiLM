import sys, glob, os, numpy as np, collections
D = sys.argv[1]
for f in sorted(glob.glob(os.path.join(D,'*.csv')))[:6]:
    lens=collections.Counter(); bob_t=[]; rows=0
    for line in open(f):
        p=line.rstrip('\n').split(',')
        if len(p)<27: lens['short']+=1; continue
        rows+=1
        body=p[26].strip()[1:-1].split()
        lens[(p[25], len(body))]+=1
        if p[2]=='24:0A:C4:C7:30:90': bob_t.append(int(p[19]))
    d=np.diff(np.array(bob_t))/1e3
    print(os.path.basename(f), dict(lens), 'Bob dt pct [1,5,25,50,75,95,99]:', np.round(np.percentile(d,[1,5,25,50,75,95,99]),2))
