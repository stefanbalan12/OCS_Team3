import numpy as np


def rga(o, rng, N=40, pc=0.9, alpha=0.5, xover='blx', mut='gauss', sel='tournament',
        sigma=0.1, b=5.0):
    lb, ub = o.lb, o.ub
    D = len(lb)
    pm = 1.0 / D
    try:
        P = rng.uniform(lb, ub, (N, D))
        F = np.array([o(x) for x in P])
        while True:
            if sel == 'tournament':
                a_, b_ = rng.integers(N, size=N), rng.integers(N, size=N)
                idx = np.where(F[a_] <= F[b_], a_, b_)
            else:
                w = 1.0 / (1.0 + F - F.min())
                idx = rng.choice(N, N, p=w / w.sum())
            p, q = P[idx[0::2]], P[idx[1::2]]
            do = rng.random((N // 2, 1)) < pc
            if xover == 'linear':
                a = rng.random((N // 2, 1))
                c1, c2 = a * p + (1 - a) * q, (1 - a) * p + a * q
            else:
                lo, hi = np.minimum(p, q), np.maximum(p, q)
                I = hi - lo
                c1 = rng.uniform(lo - alpha * I, hi + alpha * I)
                c2 = rng.uniform(lo - alpha * I, hi + alpha * I)
            C = np.empty((N, D))
            C[0::2] = np.where(do, c1, p)
            C[1::2] = np.where(do, c2, q)
            m = rng.random((N, D)) < pm
            if mut == 'gauss':
                C = np.where(m, C + sigma * (ub - lb) * rng.standard_normal((N, D)), C)
            elif mut == 'rand':
                C = np.where(m, rng.uniform(lb, ub, (N, D)), C)
            else:
                tT = o.fe / o.max_fe
                delta = 1 - rng.random((N, D)) ** ((1 - tT) ** b)
                sgn = rng.random((N, D)) < 0.5
                step = np.where(sgn, delta * (ub - C), -delta * (C - lb))
                C = np.where(m, C + step, C)
            C = np.clip(C, lb, ub)
            Fc = np.array([o(x) for x in C])
            ib = F.argmin()
            if F[ib] < Fc.min():
                iw = Fc.argmax()
                C[iw], Fc[iw] = P[ib], F[ib]
            P, F = C, Fc
    except StopIteration:
        pass
