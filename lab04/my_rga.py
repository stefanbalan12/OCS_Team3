import numpy as np

VARIANTS = {
    'Reference': {},
    'V1': dict(xover='linear', mut='nonuniform'),
    'V2': dict(alpha=0.0),
    'V3': dict(mut='rand'),
    'V4': dict(alpha=0.1),
    'V5': dict(sel='roulette'),
}


def my_rga(o, rng, N=40, pc=0.9, alpha=0.5, xover='blx', mut='gauss',
           sel='tournament', sigma=0.1, b=5.0):
    lb, ub = o.lb, o.ub
    D = len(lb)
    pm = 1.0 / D
    try:
        P = rng.uniform(lb, ub, (N, D))
        F = np.array([o(x) for x in P])
        while True:
            if sel == 'tournament':                  
                i = rng.integers(N, size=(N, 2))
                win = np.where(F[i[:, 0]] <= F[i[:, 1]], i[:, 0], i[:, 1])
            else:                                       
                w = 1.0 / (1.0 + F - F.min())
                win = rng.choice(N, size=N, p=w / w.sum())
            parents = P[win]

            C = parents.copy()
            for k in range(0, N - 1, 2):
                if rng.random() < pc:
                    p, q = parents[k], parents[k + 1]
                    if xover == 'linear':               
                        a = rng.random()
                        C[k], C[k + 1] = a * p + (1 - a) * q, (1 - a) * p + a * q
                    else:                               
                        lo, hi = np.minimum(p, q), np.maximum(p, q)
                        I = hi - lo
                        C[k] = rng.uniform(lo - alpha * I, hi + alpha * I)
                        C[k + 1] = rng.uniform(lo - alpha * I, hi + alpha * I)

            mask = rng.random((N, D)) < pm
            if mut == 'gauss':
                new = C + sigma * (ub - lb) * rng.standard_normal((N, D))
            elif mut == 'rand':                          
                new = rng.uniform(lb, ub, (N, D))
            else:                                      
                tT = o.fe / o.max_fe
                r = rng.random((N, D))
                delta = 1.0 - r ** ((1.0 - tT) ** b)
                up = rng.random((N, D)) < 0.5
                new = np.where(up, C + delta * (ub - C), C - delta * (C - lb))
            C = np.where(mask, new, C)

            C = np.clip(C, lb, ub)
            Fc = np.array([o(x) for x in C])
            ib = np.argmin(F)
            if F[ib] < Fc.min():                       
                iw = np.argmax(Fc)
                C[iw], Fc[iw] = P[ib], F[ib]
            P, F = C, Fc
    except StopIteration:
        pass
