import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else 'l3_results.csv'
df = pd.read_csv(path)

med = df.groupby(['D', 'func', 'alg']).error.median().unstack()
succ = (df.assign(ok=df.error < 1e-8)
          .groupby(['D', 'func', 'alg']).ok.sum().unstack())

print(med.to_string(float_format=lambda v: f'{v:.3g}'))
print(succ)
print(df.groupby(['alg', 'D']).fe.median())

try:
    sg = pd.read_csv('l3_sigma.csv')
    print('\nTask 2: median error of LRS (D=10) vs sigma')
    print(sg.groupby(['func', 'sigma']).error.median().unstack()
            .to_string(float_format=lambda v: f'{v:.3g}'))
except FileNotFoundError:
    pass

try:
    t3 = pd.read_csv('l3_task3.csv')
    med3 = t3.groupby(['alg', 'D']).error.median().unstack()
    succ3 = (t3.assign(ok=t3.error < 0.01)
               .groupby(['alg', 'D']).ok.sum().unstack())
    summary3 = pd.DataFrame({
        'D=2 median': med3[2],
        'D=2 runs < 0.01': succ3[2],
        'D=5 median': med3[5],
    })
    print('\nTask 3: Rastrigin (MaxFE = 1000 D, 25 runs)')
    print(summary3.to_string(float_format=lambda v: f'{v:.3g}'))
except FileNotFoundError:
    pass
