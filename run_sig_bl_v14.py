"""v14: signal-level physical attack (sigattack_v7.compute_phys, unchanged) for the published baselines."""
import sys
sys.path.insert(0, '/home/claude/work')
import run_baselines_v14 as RB          # patches run_sec_v4.Neural with the baseline factory
import baselines_v14 as B
import sigattack_v7 as SA
_f = SA.R.Neural
SA.R.Neural = lambda n: B.make('pearson') if n == 'pearson' else _f(n)
if __name__ == '__main__':
    import os
    for n in sys.argv[1].split(','):
        if not os.path.isfile(f'{SA.OUT}/{n}_phys.npz'):
            SA.compute_phys(n)
        print('done', n, flush=True)
