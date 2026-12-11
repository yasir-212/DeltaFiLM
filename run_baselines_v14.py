"""v14: published CSI-only baselines through the frozen v4 attack protocol (Table 4).
Usage: python run_baselines_v14.py fcn litenp npw_age neuralpred"""
import sys
sys.path.insert(0, '/home/claude/work')
import run_sec_v4 as R
import baselines_v14 as B

_orig = R.Neural


def factory(name):
    if name in ('npw_age', 'neuralpred'):
        return B.make(name)
    return _orig(name)


R.Neural = factory
R.POWER_BLIND |= {'fcn', 'litenp', 'npw_age', 'neuralpred'}   # none of them reads the power evidence
if __name__ == '__main__':
    for m in sys.argv[1:]:
        R.run([m])
        print('done', m, flush=True)
