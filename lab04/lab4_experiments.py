import sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from oracle import Oracle
from cec05 import make_cec05
from rs import solis_wets_search
from my_rga import my_rga, VARIANTS
from rga import rga
from my_de import de   # Task 4: own DE (asynchronous). Put the course de.py next to it to compare

D, FE, SEEDS = 10, 10000, range(1, 26)
FUNCS = ['F1', 'F2', 'F3', 'F4', 'F5']

DE_CFG = {
    'DE/rand/1/bin, F=0.5, CR=0.9': dict(strategy='rand1', cross='bin', CR=0.9),
    'DE/best/1/bin': dict(strategy='best1', cross='bin', CR=0.9),
    'DE/current-to-best/1/bin': dict(strategy='ctb1', cross='bin', CR=0.9),
    'DE/rand/1/bin, CR=0.1': dict(strategy='rand1', cross='bin', CR=0.1),
    'DE/rand/1/exp, CR=0.9': dict(strategy='rand1', cross='exp', CR=0.9),
}


def make_alg(name):
    if name in VARIANTS:                      
        return lambda o, r: my_rga(o, r, **VARIANTS[name])
    if name.startswith('lib:'):              
        return lambda o, r: rga(o, r, **VARIANTS[name[4:]])
    if name in DE_CFG:
        return lambda o, r: de(o, r, **DE_CFG[name])
    if name.startswith('NP5D'):            
        return lambda o, r: de(o, r, NP=5 * D, **DE_CFG[name[5:]])
    if name == 'SW':
        return solis_wets_search
    if name == 'RGA':
        return lambda o, r: my_rga(o, r)
    raise KeyError(name)


def work(args):
    alg, fname, seed, keep_trace = args
    F, (lo, hi) = make_cec05(D)   
    o = Oracle(F[fname], [lo] * D, [hi] * D, max_fe=FE)
    make_alg(alg)(o, np.random.default_rng(seed))
    tr = np.array(o.trace)
    tr = np.r_[tr, np.full(FE - len(tr), tr[-1])] if keep_trace else None
    return alg, fname, seed, o.best_f, o.fe, tr


def run(algs, funcs=FUNCS, keep_trace=False, out=None):
    jobs = [(a, f, s, keep_trace) for f in funcs for a in algs for s in SEEDS]
    with Pool() as p:
        res = p.map(work, jobs, chunksize=5)
    df = pd.DataFrame([r[:5] for r in res], columns=['alg', 'func', 'run', 'error', 'fe'])
    if out:
        df.to_csv(out, index=False)
    traces = {}
    if keep_trace:
        for a, f, s, _, _, tr in res:
            traces.setdefault((a, f), []).append(tr)
    return df, traces


def table(df, order):
    med = df.groupby(['alg', 'func']).error.median().unstack().loc[order, FUNCS if 'F1' in df.func.values else None]
    succ = (df.assign(ok=df.error < 1e-8).groupby(['alg', 'func']).ok.sum().unstack().loc[order])
    return med, succ


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    t0 = time.perf_counter()
    pd.set_option('display.width', 200)
    fmt = lambda v: f'{v:.3g}'
    if what in ('check', 'all'):     # Task 2: my_rga vs rga.py, same options
        order = list(VARIANTS)
        import os
        d1 = pd.read_csv('l4_table3.csv') if os.path.exists('l4_table3.csv') else run(order, out='l4_table3.csv')[0]
        d2, _ = run(['lib:' + v for v in order], out='l4_check_lib.csv')
        m1 = d1.groupby(['alg', 'func']).error.median().unstack().loc[order]
        m2 = d2.groupby(['alg', 'func']).error.median().unstack()
        m2.index = [i[4:] for i in m2.index]
        print('Task 2 check, my_rga median:\n', m1.to_string(float_format=fmt))
        print('rga.py (stand-in) median:\n', m2.loc[order].to_string(float_format=fmt))
        print('ratio my/lib:\n', (m1 / m2.loc[order]).to_string(float_format=fmt))
    if what in ('task3', 'all'):     # Table 3
        order = list(VARIANTS)
        df, _ = run(order, out='l4_table3.csv')
        print('\nTable 3 (median):\n', df.groupby(['alg', 'func']).error.median().unstack().loc[order].to_string(float_format=fmt))
        print((df.assign(ok=df.error < 1e-8).groupby(['alg', 'func']).ok.sum().unstack().loc[order]))
    if what in ('task5', 'all'):     # Table 4 + NP=5D
        order = list(DE_CFG)
        df, _ = run(order, out='l4_table4.csv')
        print('\nTable 4 (median):\n', df.groupby(['alg', 'func']).error.median().unstack().loc[order].to_string(float_format=fmt))
        print((df.assign(ok=df.error < 1e-8).groupby(['alg', 'func']).ok.sum().unstack().loc[order]))
        np5 = ['NP5D:DE/rand/1/bin, F=0.5, CR=0.9', 'NP5D:DE/current-to-best/1/bin']
        d5, _ = run(np5, out='l4_np5d.csv')
        print('\nNP=5D (median):\n', d5.groupby(['alg', 'func']).error.median().unstack().to_string(float_format=fmt))
        print('NP=10D generations:', (FE - 10 * D) // (10 * D), ' NP=5D generations:', (FE - 5 * D) // (5 * D))
    if what in ('task6', 'all'):     # comparison + convergence
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        order = ['RGA', 'DE/rand/1/bin, F=0.5, CR=0.9', 'DE/current-to-best/1/bin', 'SW']
        label = {'RGA': 'RGA (reference)', order[1]: 'DE/rand/1/bin', order[2]: 'DE/current-to-best/1/bin', 'SW': 'Solis-Wets'}
        df, tr = run(order, keep_trace=True, out='l4_task6.csv')
        print('\nTask 6 (median):\n', df.groupby(['alg', 'func']).error.median().unstack().loc[order].to_string(float_format=fmt))
        print((df.assign(ok=df.error < 1e-8).groupby(['alg', 'func']).ok.sum().unstack().loc[order]))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        x = np.arange(FE)
        for a, fn in zip(ax, ('F2', 'F5')):
            for m in order:
                T = np.maximum(np.array(tr[(m, fn)]), 1e-8)
                a.plot(x, np.median(T, 0), label=label[m])
                a.fill_between(x, *np.percentile(T, [25, 75], 0), alpha=.2)
            a.set_yscale('log'); a.set_title(f'{fn}, D = {D}, 25 runs'); a.set_xlabel('function evaluations')
        ax[0].set_ylabel('best-so-far error'); ax[0].legend()
        plt.savefig('fig_task6_convergence.png', dpi=150, bbox_inches='tight')
    print(f'Runtime: {time.perf_counter() - t0:.2f} s')
