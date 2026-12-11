"""v14: published baselines through the frozen v9 closed-loop replay (same streams, seeds, protection masks, k_b rule).
Learned baselines use seed 0, as for the detectors already in Table 6. All baselines are power-blind (no C2* search).
NeuralPred keeps its design assumption of a verified Bob history (true labels), which favours the baseline.
Usage: python stream_bl_v14.py val|test m1,m2,..."""
import sys
sys.path.insert(0, '/home/claude/work')
import stream_v9_run as SR
import stream_v7 as V7
import baselines_v14 as B

_orig = V7.load


def load(name, seed=0):
    if name == 'neuralpred':
        return B.StreamAdapter(B.NeuralPred(seeds=[0]))
    if name in ('npw_age', 'pearson'):
        return B.StreamAdapter(B.make(name))
    return _orig(name, seed)


V7.load = load
SR.INVARIANT |= {'fcn', 'litenp', 'npw_age', 'neuralpred', 'pearson'}
if __name__ == '__main__':
    for n in sys.argv[2].split(','):
        SR.evaluate(sys.argv[1], n, 'none')
