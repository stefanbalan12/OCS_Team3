import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

df = pd.read_csv('l4_task6.csv')
DR = 'DE/rand/1/bin, F=0.5, CR=0.9'
med = df.groupby(['func', 'alg']).error.median().unstack()
ranks = med.rank(axis=1)
avg = ranks.mean().sort_values()
print('average ranks:\n', avg.round(2).to_string())
print(friedmanchisquare(*[med[c] for c in med.columns]))

best = avg.index[0]
p = {a: wilcoxon(med[best], med[a]).pvalue for a in med.columns if a != best}
k, prev = len(p), 0
print('Wilcoxon on the 5 medians vs best =', best)
for i, (a, pv) in enumerate(sorted(p.items(), key=lambda t: t[1])):
    adj = max(prev, min(1.0, (k - i) * pv)); prev = adj
    print(f'  {a}: p={pv:.4g}  Holm={adj:.4g}')

print('\nper function, paired Wilcoxon over 25 runs, DE/rand/1 vs RGA:')
for f in sorted(df.func.unique()):
    x = df[(df.func == f) & (df.alg == DR)].sort_values('run').error.values
    y = df[(df.func == f) & (df.alg == 'RGA')].sort_values('run').error.values
    print(f'  {f}: p={wilcoxon(x, y).pvalue:.3g}')
