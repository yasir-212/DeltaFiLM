import sys, glob, os
tr = sorted(glob.glob(os.path.join(sys.argv[1],'*.csv'))); te = sorted(glob.glob(os.path.join(sys.argv[2],'*.csv')))
def keys(f):
    s=set()
    for line in open(f):
        p=line.split(',')
        if len(p)>20: s.add((p[2],p[19]))  # mac + local µs timestamp
    return s
TE={os.path.basename(f):keys(f) for f in te}
for f in tr:
    k=keys(f); best=max(TE.items(), key=lambda kv: len(k & kv[1]))
    print(os.path.basename(f), len(k), '-> max overlap with', best[0], len(k & best[1]))
