import sys, glob, os, pandas as pd, numpy as np
D = sys.argv[1]
names = ['type','role','mac','f3','rssi','rate','sig_mode','mcs','bw','smoothing','not_sounding','aggregation','stbc','fec','sgi','noise','ampdu','channel','sec_ch','local_ts','ant','sig_len','rx_state','rt_set','real_ts','len','csi','end']
for f in sorted(glob.glob(os.path.join(D,'*.csv')))[:40]:
    df = pd.read_csv(f, header=None, names=names)
    df = df[df.mac.isin(['24:0A:C4:C7:30:90','24:0A:C4:C7:41:24'])]
    out = [os.path.basename(f)]
    for c in ['f3','rate','sig_mode','mcs','bw','smoothing','not_sounding','aggregation','stbc','fec','sgi','channel','ant','sig_len','len']:
        g = df.groupby('mac')[c].agg(lambda s: ','.join(map(str, sorted(s.unique())[:4])))
        if g.nunique()>1 or any(',' in v for v in g.values):
            out.append(f"{c}:{dict(g)}")
    # timing
    for m,lab in [('24:0A:C4:C7:30:90','B'),('24:0A:C4:C7:41:24','M')]:
        t = df[df.mac==m].local_ts.values/1e3
        if len(t)>2: out.append(f"{lab} dt_med={np.median(np.diff(t)):.1f}ms n={len(t)} rssi={df[df.mac==m].rssi.mean():.1f}")
    print(' | '.join(out))
