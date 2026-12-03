import numpy as np

def de(o, rng, NP=None, F=0.5, CR=0.9, strategy='rand1', cross='bin'):
    lb, ub = o.lb, o.ub
    D = len(lb)
    NP = NP or 10 * D
    try:
        X = rng.uniform(lb, ub, (NP, D))
        fit = np.array([o(x) for x in X])
        ib = int(fit.argmin())
        while True:
            for i in range(NP):
                r = rng.permutation(NP)
                r = r[r != i][:3]
                if strategy == 'rand1':
                    v = X[r[0]] + F * (X[r[1]] - X[r[2]])
                elif strategy == 'best1':
                    v = X[ib] + F * (X[r[0]] - X[r[1]])
                else:                                     # current-to-best/1
                    v = X[i] + F * (X[ib] - X[i]) + F * (X[r[0]] - X[r[1]])
                v = np.clip(v, lb, ub)                   
                jr = rng.integers(D)
                if cross == 'bin':
                    mask = rng.random(D) < CR
                    mask[jr] = True
                else:                                     # exponential
                    mask = np.zeros(D, bool)
                    j, L = jr, 0
                    while True:
                        mask[j] = True
                        j = (j + 1) % D
                        L += 1
                        if rng.random() >= CR or L >= D:
                            break
                u = np.where(mask, v, X[i])
                fu = o(u)
                if fu <= fit[i]:
                    X[i], fit[i] = u, fu
                    if fu < fit[ib]:
                        ib = i
    except StopIteration:
        pass
